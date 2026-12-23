# Code Benchmark Prompts

Full prompt sets by context length (Qwen3.8-27B tokenizer, exact token counts including chat template and fixed-width anti-cache salt, zero text repetition):

- **[1K (`1,024` tokens)](code/1k.md)**
- **[4K (`4,096` tokens)](code/4k.md)**
- **[8K (`8,192` tokens)](code/8k.md)**
- **[16K (`16,384` tokens)](code/16k.md)**

Generated reproducibly by [`benchmarks/build_corpus.py`](../build_corpus.py). Each case keeps the same task across all four context lengths while extending the contiguous excerpt from the source document.

## Cases

### 1. CPython 3.13 Lib/tarfile.py

- **License**: `PSF-2.0`
- **Source**: https://raw.githubusercontent.com/python/cpython/v3.13.0/Lib/tarfile.py
- **Task**: Review the attached excerpt of CPython's `tarfile.py`. Explain how extraction filters and member path/link validation prevent directory traversal attacks, identify any subtle edge cases in the code shown, and propose concrete unit tests.

### 2. CPython 3.13 Lib/typing.py

- **License**: `PSF-2.0`
- **Source**: https://raw.githubusercontent.com/python/cpython/v3.13.0/Lib/typing.py
- **Task**: Analyze the attached excerpt of CPython's `typing.py`. Explain how generic type caching and parameter substitution work in this code, point out potential memory or performance pitfalls, and suggest a clean refactoring for one hot path.

### 3. CPython 3.13 Lib/argparse.py

- **License**: `PSF-2.0`
- **Source**: https://raw.githubusercontent.com/python/cpython/v3.13.0/Lib/argparse.py
- **Task**: Examine the attached excerpt of CPython's `argparse.py`. Trace how argument formatting, action registration, or prefix matching behaves, highlight edge cases that can surprise callers, and write a minimal patch or regression test suite.

### 4. Go 1.23 src/net/http/transport.go

- **License**: `BSD-3-Clause`
- **Source**: https://raw.githubusercontent.com/golang/go/go1.23.0/src/net/http/transport.go
- **Task**: Audit the attached excerpt of Go's `net/http/transport.go`. Explain how idle connection pooling, cancellation, or timeout handling is coordinated across goroutines in this code, and identify potential race or resource-leak hazards.

### 5. Go 1.23 src/net/http/server.go

- **License**: `BSD-3-Clause`
- **Source**: https://raw.githubusercontent.com/golang/go/go1.23.0/src/net/http/server.go
- **Task**: Review the attached excerpt of Go's `net/http/server.go`. Walk through how requests, response writers, or connection state transitions are managed here, and design targeted concurrency tests covering graceful shutdown edge cases.

### 6. serde_json v1.0.128 src/de.rs

- **License**: `MIT OR Apache-2.0`
- **Source**: https://raw.githubusercontent.com/serde-rs/json/v1.0.128/src/de.rs
- **Task**: Analyze the attached excerpt of Rust's `serde_json` deserializer (`src/de.rs`). Explain how recursion limits, number parsing, or zero-copy borrowing interact with lifetime safety and error reporting, and propose focused fuzzing targets.

### 7. stb_image.h (commit f58f558)

- **License**: `MIT OR Public Domain`
- **Source**: https://raw.githubusercontent.com/nothings/stb/f58f558c120e9b32c217290b80bad1a0729fbb2c/stb_image.h
- **Task**: Perform a memory-safety and integer-overflow review of the attached excerpt of `stb_image.h`. Identify the key defensive checks used when decoding untrusted image headers/buffers, and write a checklist for fuzz-testing this parser.

### 8. Lua 5.4.7 lparser.c

- **License**: `MIT`
- **Source**: https://raw.githubusercontent.com/lua/lua/v5.4.7/lparser.c
- **Task**: Inspect the attached excerpt of Lua 5.4.7's single-pass parser (`lparser.c`). Explain how expression descriptors (`expdesc`), local variable scoping, and bytecode emission work together without building an explicit AST.
