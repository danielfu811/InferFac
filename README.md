# InferFac

**Shared infrastructure. Specialized engines. Maximum performance.**

InferFac is an AI-driven inference engine factory for building, optimizing, and deploying model-specific LLM inference engines across heterogeneous GPU architectures.

Rather than forcing every model and hardware platform into one universal inference runtime, InferFac combines reusable serving infrastructure with specialized execution engines tailored to a particular model architecture and target hardware.

## Motivation

LLM architectures and serving requirements are evolving rapidly. New model generations can introduce substantial changes to attention mechanisms, model structure, memory requirements, and computational patterns.

Examples include:

- **OpenAI:** The evolution from GPT-3.5 and GPT-4 to GPT-4o and reasoning-oriented o-series models illustrates how quickly model capabilities and serving requirements can change. The complete architectures of these proprietary models are not publicly disclosed, so these examples demonstrate product evolution rather than specific architectural claims.
- **DeepSeek:** The progression from DeepSeek-V2 to DeepSeek-V3 and DeepSeek-R1 highlights the emergence and growing importance of techniques such as Multi-head Latent Attention (MLA), Mixture-of-Experts (MoE), and reasoning-oriented model development.

This evolution creates several challenges for inference infrastructure.

### 1. Short model life cycles

Model architectures, execution patterns, and optimization priorities can change significantly between generations. An inference engine must adapt quickly instead of assuming that today's architecture will remain dominant for years.

### 2. Technical debt in universal inference engines

A general-purpose engine accumulates implementations, compatibility layers, special cases, and conditional execution paths as it supports more models. Maintaining older architectures can increase complexity and divert engineering effort from optimizing newer models.

### 3. Architectural changes within model families

A newer model is not necessarily a minor revision of its predecessor. Even models in the same family may differ substantially in attention mechanisms, KV-cache representation, expert routing, tensor layouts, and execution requirements. Optimizations for an older generation may not transfer efficiently to the next.

### 4. Underutilized hardware specialization

GPU platforms differ in compute capabilities, memory hierarchy, bandwidth, specialized matrix instructions, and kernel performance characteristics. A universal implementation may need to compromise to support multiple devices and architectures.

InferFac aims to optimize an engine for a specific **model architecture × target hardware** combination, allowing execution paths, kernels, memory layouts, and scheduling strategies to exploit the target platform's strengths.

## Approach

InferFac separates inference infrastructure into two complementary categories.

### Reusable infrastructure

Components that can be shared across models and hardware platforms wherever practical:

- **Gateway:** API endpoints, request handling, routing, and protocol compatibility.
- **Scheduler:** Request scheduling, batching, concurrency management, and execution coordination.
- **KV-cache management:** Cache allocation, reclamation, lifecycle management, and resource coordination.
- **Memory management:** GPU memory allocation, resource tracking, and memory lifecycle.
- **Monitoring:** Request metrics, throughput, latency, GPU utilization, and system health.

### Specialized execution engines

Compute-intensive components are selected, generated, or optimized for the target model and hardware:

- Model-specific execution logic and operator implementations.
- Attention implementations and KV-cache access kernels.
- Optimized GEMM, normalization, activation, and positional-encoding operations.
- Hardware-specific kernel selection, fusion, and tuning.
- Model-specific memory layouts and execution strategies.

The factory composes these specialized components with reusable infrastructure to produce a validated inference engine.

## Conceptual Architecture

```text
                     InferFac Factory
                            |
                     Factory Agent
                            |
             Model Analysis and Hardware Profiling
                            |
                  Engine Generation Pipeline
                            |
             +--------------+--------------+
             |                             |
      Reusable Infrastructure       Specialized Execution
             |                             |
      +------+-------+              +------+-------+
      |      |       |              |      |       |
   Gateway Scheduler KV Cache     Model   Kernels Hardware
      |      |       |             Logic           Backend
      +------+-------+              +------+-------+
             |                             |
             +-------------+---------------+
                           |
                  Inference Engine
                           |
                    GPU Execution
```

## Core Components

- **Factory Agent:** An intelligent agent that analyzes model architectures, identifies execution requirements, and orchestrates engine construction.
- **Common Runtime:** Reusable infrastructure for request scheduling, memory management, KV-cache management, batching, and execution coordination.
- **Kernel Ecosystem:** Reusable and specialized GPU kernels built with technologies such as CUDA, Triton, and CUTLASS.
- **Hardware Backends:** Pluggable execution backends, initially targeting NVIDIA CUDA, with AMD ROCm/HIP as a potential additional backend.
- **Engine Generator:** Composes and specializes runtime components and kernels for a model and hardware target.
- **Validation and Benchmarking:** Tests correctness, numerical behavior, reliability, and performance before an engine is packaged for deployment.

## Repository Layout

The repository separates the factory's reusable inputs and orchestration from its self-contained engine outputs.

```text
InferFac/
|-- gateway/                     # API endpoints, routing, request handling
|-- dashboard/                   # Lightweight HTTP server and browser status UI
|-- engine-components/           # Reusable inputs for engine construction
|   |-- runtime/                 # Scheduling, batching, memory management
|   |-- kv-cache/                # KV-cache management components
|   |-- expert-cache/            # MoE expert residency and cache management
|   |-- models/                  # Architecture-specific building blocks
|   |-- kernels/                 # GPU kernels and library adapters
|   |-- backends/                # Hardware-specific platform services
|   `-- interfaces/              # Component contracts
|-- InferFac-Agent/              # Engine-generation control plane
|   |-- analysis/                # Model analysis and hardware profiling
|   |-- composition/             # Component selection and specialization
|   |-- generation/              # Source and build-system generation
|   |-- optimization/            # Tuning and benchmark-driven selection
|   |-- validation/              # Generated-engine validation orchestration
|   `-- templates/               # Standalone engine project templates
|-- Output-Engines/              # Self-contained generated engine projects
|-- tests/                       # Tests for the factory repository
|   |-- components/              # Reusable component correctness
|   |-- agent/                   # Analysis, composition, generation behavior
|   |-- gateway/                 # Protocol and routing behavior
|   `-- e2e/                     # Generate, isolated build, test, serve
`-- docs/                        # Architecture and contributor documentation
```

These directories currently provide a scaffold, not implemented inference functionality. Empty directories are tracked with `.gitkeep` placeholders; remove a placeholder when adding that directory's first real file.

The [engine architecture design](docs/engine-architecture-design.md) describes the initial PC-friendly deployment: a standalone Python gateway, a local multithreaded engine process, and an optional dashboard HTTP process.

### Self-contained output engines

Each generated engine lives under `Output-Engines/<model>/<target>-<variant>/`, where the variant distinguishes configurations such as precision and execution strategy. The following is the intended output structure, not an engine already included in the repository:

```text
Output-Engines/<model>/<target>-<variant>/
|-- src/                         # Specialized execution and required components
|-- include/                     # Engine public interfaces
|-- kernels/                     # Selected or generated GPU kernels
|-- configs/                     # Build and execution configuration
|-- tests/                       # Unit, numerical, integration, smoke tests
|-- benchmarks/                  # Engine-specific performance measurements
|-- third_party/                 # Vendored dependencies, when appropriate
|-- CMakeLists.txt               # Standalone build entry point
|-- manifest.json                # Provenance and compatibility requirements
`-- README.md                    # Build, test, and run instructions
```

An output engine must build, test, and run outside the InferFac checkout:

- Include the required reusable component source, specialized implementations, and relevant unit tests. Do not reference the factory checkout through imports, symlinks, or build paths.
- Do not require `InferFac-Agent/` or the repository's `gateway/` to execute. The gateway is an optional serving layer, not a dependency of standalone engine execution.
- Declare external toolchains and libraries explicitly, with pinned versions and reproducible dependency setup. External model weights must have a pinned revision and retrieval instructions.
- Record model and component revisions, target GPU compatibility, precision, kernel choices, toolchain versions, and validation results in the engine manifest.
- Include all licenses and notices required by copied components and vendored dependencies.

The agent selects or generates tests alongside the components it includes. Root `tests/` validates the factory and reusable inputs; each output engine's `tests/` validates that specific deliverable. Factory end-to-end tests must build and test an exported engine in isolation, without access to the factory checkout.

## Design Principles

1. **Specialize where it matters.** Optimize model execution for the target architecture and hardware rather than forcing every workload through one universal path.
2. **Reuse where it makes sense.** Keep common infrastructure independent of model-specific execution details wherever practical.
3. **Performance first.** Exploit target hardware through specialized kernels, memory layouts, and execution strategies.
4. **Modularity.** Separate common runtime infrastructure, model-specific logic, and hardware-specific implementations.
5. **AI-native development.** Use agents to assist with model analysis, engine composition, kernel selection, benchmarking, and optimization.
6. **Validate before deployment.** Treat correctness, numerical parity, stress testing, and performance measurement as essential parts of engine generation.

## Technology Direction

The project is intended to explore a systems-oriented stack:

| Area | Candidate technologies |
|---|---|
| Inference runtime | C++ |
| GPU programming | CUDA C++, HIP |
| Kernel development | Triton, CUTLASS, custom kernels |
| Matrix operations | cuBLASLt, rocBLAS |
| Multi-GPU communication | NCCL, RCCL |
| Factory agent and automation | Python |
| Gateway | Python |
| Monitoring HTTP server and UI | To be determined |

These are candidate technologies, not a statement that every component is already implemented.

## Roadmap

The development plan is expected to evolve. Initial milestones may include:

1. **Runtime foundation:** Establish the C++ runtime, GPU abstraction, memory management, and execution interfaces.
2. **Reusable serving infrastructure:** Implement request scheduling, KV-cache management, and gateway integration.
3. **First specialized engine:** Support an initial model architecture on a selected NVIDIA GPU target.
4. **Kernel integration:** Evaluate CUDA, Triton, and library-provided kernels; add benchmarking and kernel selection.
5. **Engine generation:** Introduce automated model analysis and engine composition.
6. **Additional hardware support:** Explore an AMD ROCm/HIP backend and validate portability without sacrificing hardware-specific performance.

## Long-Term Vision

When a new model architecture emerges, InferFac should be able to analyze its computational characteristics, identify reusable infrastructure, select or generate specialized execution components, optimize them for target hardware, and produce a validated inference engine.

The goal is to make supporting a new model an engine-generation workflow rather than a major rewrite of a universal inference runtime.

**InferFac — One factory. Specialized engines. Maximum hardware potential.**
