# Third-party notices

The tracky wheel contains a compiled extension module. It links the Rust crates
below. Their licences apply to those parts.

## numpy (the rust-numpy crate), BSD-2-Clause

```text
BSD 2-Clause License

Copyright (c) 2017, Toshiki Teramura
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Crates offered under MIT OR Apache-2.0

tracky uses each of these under the Apache License, Version 2.0. The full text
is in `LICENSE-APACHE`, which ships next to this file. None of them includes a
`NOTICE` file.

| Crate | Version |
|---|---|
| libc | 0.2.192 |
| matrixmultiply | 0.3.11 |
| ndarray | 0.17.2 |
| num-complex | 0.4.6 |
| num-integer | 0.1.47 |
| num-traits | 0.2.19 |
| once_cell | 1.21.4 |
| portable-atomic | 1.15.0 |
| portable-atomic-util | 0.2.8 |
| pyo3 | 0.30.1 |
| pyo3-ffi | 0.30.1 |
| rawpointer | 0.2.1 |
| rustc-hash | 2.1.5 |

The NumPy Python package is a dependency that is installed separately. It is not
part of the tracky wheel.

Update this file when `Cargo.lock` changes.
