# Engine Architecture Design

Status: proposed high-level architecture. This document defines process boundaries, worker responsibilities, communication flows, and resource ownership. It does not define module APIs, queue implementations, or kernel interfaces.

## 1. Goal and initial scope

InferFac's first target is a factory for PC-friendly LLM inference engines. A generated engine specializes execution for one model architecture and a declared hardware target, while remaining independently buildable, testable, and runnable.

The initial deployment targets a single PC with one supported GPU and host RAM. Limited VRAM, limited CPU resources, and competition with other desktop applications are normal operating conditions. The architecture must support bounded resource use and must not assume that all available machine memory belongs to inference.

The first serving topology consists of:

1. A standalone Python gateway accepting OpenAI-compatible chat requests from localhost or a trusted personal/home network.
2. A local engine process containing all inference workers and model execution state.
3. An optional lightweight HTTP server process displaying engine statistics and status in a browser.

The factory agent is a build-time and optimization-time tool, not a serving process. Distributed serving, multi-GPU execution, and a general-purpose plugin framework are outside the first target.

## 2. Process architecture

```text
 Local clients                Home LAN clients
       |                            |
       +----------- HTTP(S) --------+
                      |
          +-----------v------------+
          | Python gateway process |
          | OpenAI chat API        |
          | HTTP / SSE connections |
          +-----------+------------+
                      |
          Local bidirectional IPC
          requests / output / control
                      |
 +--------------------v------------------------------------------+
 | Engine process                                                |
 |                                                               |
 |  Request I/O worker <----> Scheduler <----> Model runner        |
 |  tokenize/detokenize       batching        backend execution   |
 |                               |                 |             |
 |                               +------v----------+             |
 |                                Expert-cache worker            |
 |                                optional for MoE               |
 |                                                               |
 |  Worker counters/events ---> Monitor worker ---> Status IPC    |
 +-----------------------------------------------------+---------+
                                                       |
                                         +-------------v---------+
                                         | Lightweight HTTP      |
                                         | dashboard process     |
                                         +-------------+---------+
                                                       |
                                                    Browser
```

Arrows describe logical communication, implemented through explicit messages and thread-safe queues inside the engine. They do not imply shared mutable worker state.

The gateway and engine communicate on the same host. Clients on the trusted personal/home network connect to the gateway, not directly to engine IPC. Initially, one gateway serves one engine; multi-engine routing is deferred. Public Internet serving, untrusted networks, and multi-tenant isolation are outside the initial scope.

### Gateway process

The gateway owns HTTP connections, request validation, admission limits at the API boundary, and OpenAI-compatible response formatting. The initial API is `POST /v1/chat/completions`, supporting both non-streaming responses and streaming via server-sent events (SSE).

Compatibility must be explicit: publish the supported request fields and response behavior, and reject unsupported features clearly rather than silently ignoring them. Compatibility does not imply immediate support for tools, multimodal inputs, or every OpenAI endpoint.

The gateway forwards normalized chat requests to the engine and converts engine events into HTTP responses or SSE chunks. It does not load model weights, own KV cache, perform tokenization, or schedule GPU work.

Loopback binding is the default. Access from a trusted personal/home network requires explicitly binding to a LAN interface. Plain HTTP without authentication is supported in this trusted-use profile; API-key authentication and TLS are optional, not baseline requirements. Do not expose this profile through public port forwarding or Internet tunnels.

Keep the initial gateway lightweight: no mandatory identity service, certificate management, or tenant isolation. Basic request validation, request-size limits, concurrency limits, and timeouts remain necessary to protect PC memory and responsiveness, including during accidental overload.

### Engine process

The engine owns model and tokenizer assets, request execution, CPU/GPU inference resources, and internal telemetry. The intended implementation is C++ with target-specific backend and kernel code.

The engine exposes a local request/control interface independent of HTTP. A standalone test client or CLI can use that interface without the Python gateway. Neither gateway code nor the factory agent is required to execute the engine.

### Dashboard HTTP process

The standalone HTTP server and browser UI live in the repository's `dashboard/` directory, separate from the gateway and engine components.

The dashboard server serves a small browser UI and a read-only status endpoint. It consumes snapshots from the engine monitor worker over a separate local status interface; it does not inspect worker objects or poll the scheduler directly.

It is optional and independently restartable. Stopping it must not affect inference, and it must display disconnected or stale status rather than presenting old data as current. It binds to loopback by default. Optional home LAN access follows the gateway's trusted-network profile, without mandatory authentication or TLS.

The HTTP implementation and frontend framework are deferred. The initial dashboard needs no model dependencies, database, or external monitoring service.

## 3. Engine workers and ownership

These are logical worker roles. The baseline uses one thread per enabled role, with the expert-cache worker omitted when unnecessary. Backend library threads and bounded tokenizer/helper pools count toward the same CPU budget; they are not unrestricted additional parallelism.

| Worker | Responsibilities | Owned state |
|---|---|---|
| Request I/O | Receive gateway messages, apply the model chat template, tokenize inputs, detokenize outputs, send response events, propagate cancellation | IPC sessions, request-to-session mapping, tokenizer state, incremental detokenization state |
| Scheduler | Admit tokenized requests, prepare batches, coordinate prefill/decode, manage request lifecycle and logical KV-cache allocation | Pending/active requests, scheduling policy, KV block ownership and reservations |
| Model runner | Execute scheduled work on the target backend, launch kernels and transfers, sample tokens, report completion | Execution context, model execution state, device streams/events, in-flight execution resources |
| Expert-cache manager | Manage MoE expert residency, load/prefetch experts, coordinate transfers and eviction | Expert residency metadata, staging buffers, expert-cache allocations and pin counts |
| Monitor | Collect counters and events, publish health and resource snapshots | Aggregated statistics, snapshot sequence and freshness |

### Request I/O worker

This worker multiplexes request input, engine output, and control messages. Receiving new requests must not prevent it from draining completed output or handling disconnects.

Tokenization and detokenization belong on the engine side so the selected tokenizer, chat template, and model revision remain consistent. Large prompts must not monopolize the I/O loop: use bounded work slices or a bounded helper pool when needed, preserving output order per request. The precise execution mechanism is deferred.

Incremental detokenization must handle tokens that do not individually form complete text. The worker preserves per-request text/stop state and must not emit text beyond a matched stop sequence. Token-level stopping can occur in model execution; if a text stop is detected here, notify the scheduler to end the request. Usage counts derive from tokens, not emitted text fragments.

### Scheduler worker

The scheduler is the authority for request state and logical KV-cache ownership. It selects prefill/decode work and reserves capacity before dispatch. Continuous batching and bounded prefill chunks should prevent long prompts from indefinitely blocking active decoding requests.

Batch preparation here means selecting sequences, token positions, and resource mappings. Backend-specific tensor preparation remains with the runner, avoiding GPU operations in scheduler policy code.

The scheduler does not launch model kernels or synchronously wait for expert transfers. For the initial implementation, allow one execution plan in flight while continuing to process admissions and control events. More advanced overlap is a later optimization.

KV-cache representation remains model-specific. Sharing allocation and lifecycle infrastructure must not force conventional attention and MLA into the same physical layout.

### Model runner worker

The runner executes an immutable plan using referenced resources whose lifetimes are protected until device work completes. It returns token results, execution status, and resource-release information to the scheduler.

Submitting GPU work is not completion. Completion messages must identify when results are readable and referenced resources are safe to reuse, using backend synchronization primitives without requiring a device-wide synchronization after every operation.

The runner coordinates actual MoE expert demand with the expert-cache worker. It may wait for a required expert-ready event, but that wait must not hold scheduler locks or require a new scheduler decision.

### Expert-cache management worker

This worker is enabled for generated MoE engines that use partial expert residency. Dense models, or configurations with all experts permanently resident, do not require a separate expert-cache thread.

The initial cache hierarchy is GPU VRAM backed by host RAM. Expert placement and transfer policies are specialized for the model and hardware. Disk-backed expert paging is a later capability, not a baseline assumption.

Actual routing can become known only during layer execution. Scheduler hints and prefetch predictions are advisory; the runner must be able to request a missing expert directly and wait for its readiness. If the selected backend cannot suspend at that boundary, engine generation must choose a compatible resident or offloaded execution strategy rather than assume predictions always succeed.

Experts in use by device work are pinned until completion. Eviction must not overwrite live weights. Transfer completion is made visible through explicit events; residency metadata alone is not proof that weights are ready to use.

### Monitor worker

The monitor collects lightweight counters and bounded events without taking long-lived scheduler or runner locks. Sampling is low frequency and configurable. A slow dashboard must never block inference workers.

Snapshots include process readiness, request counts, queue depths, active batch size, token throughput, time to first token, inter-token latency, KV usage, memory budgets/usage, expert-cache hits/misses/transfers when enabled, and recent error counts.

Request contents and generated text are excluded from telemetry by default.

## 4. Communication model

### Between processes

Use local bidirectional IPC for gateway-engine traffic, with a platform-appropriate local socket transport. Unix-domain sockets are a candidate on Unix; named pipes or authenticated loopback connections are alternatives on other targets. The wire encoding and final transport choice are deferred.

The logical protocol needs:

- Startup handshake containing protocol compatibility, engine identity, readiness, and supported capabilities.
- Request submission with request identity, deadline, chat content, and generation parameters.
- Ordered output events carrying text deltas, usage, completion reason, or error.
- Control messages for cancellation, connection/session cleanup, and graceful shutdown.

Request identity includes a session or engine-instance generation so messages from a previous connection or engine restart cannot be mistaken for current work. Output events carry a per-request sequence number and one logical terminal result. Delivery of that terminal result is not guaranteed after transport failure.

IPC messages carry text and metadata, not GPU pointers or model tensors. Frame sizes and per-session buffering are bounded. Local IPC access must be restricted to authorized users/processes.

### Inside the engine

All inter-worker queues are thread-safe and bounded. Queue choice, capacity, and synchronization implementation are later design decisions.

| Logical channel | Producer -> consumer | Contents |
|---|---|---|
| Request admission | Request I/O -> scheduler | Tokenized request and generation parameters |
| Request control | Request I/O -> scheduler | Cancellation, disconnect, deadline updates |
| Execution plans | Scheduler -> runner | Batch work and protected resource references |
| Execution completions | Runner -> scheduler | Tokens, completion status, resource retirement |
| Response events | Scheduler -> request I/O | Ordered token/status events for detokenization and delivery |
| Expert demand/hints | Runner/scheduler -> expert cache | Required experts or advisory prefetch work |
| Expert readiness | Expert cache -> runner/scheduler | Ready/failure events and residency status relevant to each recipient |
| Telemetry | Workers -> monitor | Bounded events and sampled counters |

Logical channels may share an implementation, but control and mandatory completion traffic must retain progress when request or output queues are full. Telemetry may be sampled, coalesced, or dropped; request results and resource-retirement events must not be silently dropped.

Use single-writer ownership where possible, immutable messages, and explicit buffer lifetimes. Avoid a global engine lock. No worker may block on a queue push while holding a lock needed by that queue's consumer.

### Backpressure

Bound the number of admitted requests, queued prompt tokens/bytes, buffered output bytes, and outstanding execution/cache work. A request-count limit alone is insufficient for large prompts.

When capacity is exhausted, reject new admission with an explicit overload result or wait only within a configured deadline. The gateway maps engine overload to a documented HTTP error before streaming begins; after streaming begins, use the documented streaming failure behavior.

A slow client must not stall unrelated requests. Limit its buffered output, stop scheduling additional work for it, and cancel it if the configured grace period expires. Reserve enough completion/output capacity for already-dispatched work so results can still be retired safely.

Control processing and completion draining remain active under overload. Queue waits use notifications rather than idle busy-spinning.

## 5. End-to-end request flow

1. The gateway accepts and validates a chat request, assigns a session-scoped identity, and submits it over local IPC.
2. The request worker applies the engine's chat template, tokenizes the prompt, validates token/context limits, and forwards it for scheduling.
3. The scheduler admits it within memory and queue budgets, reserves KV capacity, and selects bounded prefill work.
4. The runner executes the plan. For MoE execution it requests required experts, waits for transfer readiness when needed, and protects live resources.
5. After safe execution completion, the scheduler updates request/KV state and forwards token results to the request worker.
6. The request worker incrementally detokenizes results. The gateway streams deltas or accumulates a bounded non-streaming response.
7. Scheduling and execution repeat until a stop condition, length limit, cancellation, deadline, or error.
8. The scheduler retires the request after outstanding device references are safe, reclaims its KV resources, and emits its terminal result.

Per-request ordering is preserved even if different requests finish out of order. Gateway disconnects cancel requests associated with that session; disconnected work is not implicitly resumed or replayed.

## 6. PC-friendly resource policy

The factory selects compatible model, precision, kernel, and memory strategies for a declared PC profile. The generated engine validates the profile against the actual machine at startup; unsupported configurations fail clearly rather than silently overcommitting resources.

The memory plan accounts for resident weights, KV cache, expert cache, execution workspace, graph-capture buffers when used, transfer staging, and a safety margin. Host RAM, pinned host memory, CPU thread count, and output buffers also have explicit limits.

The scheduler owns KV reservations, the expert manager owns its assigned cache budget, and the runner owns execution workspace. All operate within one coordinated process-level budget. Initial budgets are established at startup; live budget rebalancing is deferred so independent allocators cannot each assume ownership of all remaining VRAM.

For the first target:

- Prefer bounded concurrency and predictable interactivity over maximum server throughput.
- Use quantized weights or host-backed expert caching only when supported and numerically validated for that engine.
- Reject or queue requests that exceed the configured budget; do not rely on operating-system swapping or recoverable GPU allocation failures for normal scheduling.
- Keep GPU submission on the runner; cache-worker transfers use explicitly coordinated backend streams/events.
- Make dashboard collection optional and cheap, and cap helper-library CPU parallelism.
- Start without GPU/CPU weight duplication beyond the declared loading, residency, and staging plan.

PC-friendly does not guarantee that any model fits any PC. Supported configurations and expected memory requirements are part of each generated engine's manifest and documentation.

## 7. Lifecycle and failure handling

### Startup

The engine validates configuration, initializes its workers/backend, loads required assets, establishes memory budgets, and performs any required warmup. Readiness is reported only when requests can execute. Optional dashboard startup is independent. The gateway reports temporary unavailability until the engine is ready.

### Cancellation and deadlines

The request worker forwards cancellation promptly through the control path. The scheduler stops dispatching new work for that request, discards late results as appropriate, and releases resources only after in-flight device work is safe.

Cancellation does not assume that arbitrary GPU kernels can be preempted. Cache waits and blocked operations need bounded timeouts or failure paths. A request reaches one logical terminal state even if cancellation races with normal completion.

### Failures

Request-specific validation or execution errors terminate the affected request when isolation is safe. Fatal backend errors or a failed critical worker mark the engine unhealthy, stop admission, and trigger orderly shutdown or process exit.

Gateway IPC loss cancels that session's outstanding work. Engine process loss causes the gateway to fail affected requests; it must not automatically replay partially generated requests. Dashboard failure has no effect on inference. A failed monitor worker disables status reporting or marks it stale without corrupting request execution.

Before HTTP response headers are sent, the gateway returns an appropriate API error. After an SSE response starts, it reports failure according to the documented streaming contract and closes the stream; it cannot change the HTTP status retroactively.

### Shutdown

Stop new admissions, continue draining control and completion traffic, and allow active requests to finish within a configured grace period. Cancel remaining requests, settle or abort backend work safely, then stop dependent workers and release resources. Queue shutdown must wake blocked producers/consumers rather than strand threads. A hard shutdown deadline permits process termination if device work cannot be recovered.

Process supervision may be provided by a launcher or the operating system; it is not another inference worker role.

## 8. Generated-engine deliverable and validation

Each `Output-Engines/<model>/<target>-<variant>/` project includes the selected runtime, workers, backend, kernels, tokenizer integration, IPC support, relevant tests, build configuration, and provenance manifest.

It must build and run outside the InferFac checkout, without importing `engine-components/`, the factory agent, or repository gateway code. Pinned external model/tokenizer assets and explicitly declared dependencies are permitted. A serving bundle may package gateway/dashboard artifacts alongside the engine, but neither is required for standalone execution.

Necessary generated-engine validation includes:

- Unit tests for selected scheduling, KV lifecycle, queue/control handling, tokenization, and expert-cache behavior where applicable.
- Numerical checks against an appropriate reference for the model, precision, and hardware strategy.
- Request-flow tests covering streaming and non-streaming delivery, ordering, stop conditions, and token usage.
- Stress tests for saturated queues, slow consumers, concurrent cancellation, memory limits, expert misses, and shutdown while work is in flight.
- An isolated build and standalone IPC smoke test without the factory checkout or gateway.

Factory-level integration tests additionally cover Python gateway compatibility, default loopback binding, and explicit home LAN access configuration without mandatory authentication or TLS. Dashboard tests verify snapshot freshness and that a slow or disconnected status consumer cannot stall inference.

## 9. Decisions deferred to component design

The architecture establishes the process/thread roles, bounded message passing, resource ownership, standalone output requirement, and single-PC priority. The following remain open:

- Concrete local IPC transport, message encoding, and protocol schemas.
- Queue algorithms, capacities, notification mechanisms, and helper-pool sizing.
- Scheduler fairness, prefill chunking, and execution-plan representation.
- Model-specific KV layouts and expert-cache placement/prefetch policies.
- GPU transfer overlap, graph capture, and asynchronous runner implementation.
- HTTP framework, exact OpenAI compatibility matrix, and dashboard presentation.
- Initial model, GPU profile, precision, and measured acceptance thresholds.

These choices should be resolved against the first model/hardware target rather than by introducing universal abstractions in advance.
