# Origin of the PTX listings

These text files were generated from CloudRift's [Emmy](https://github.com/cloudrift-ai/emmy) `PagingProgram` using emmy-ml 0.3.27. The upstream project distributes its code under the [Apache License 2.0](LICENSE). We separated the compiler listing at kernel boundaries and removed the display headers. No kernel instructions were edited.

The [manifest](manifest.json) records each file's SHA-256 and the size of the ELF object emitted by ptxas. The binary objects are temporary. The [generator](../../emmy_moe/codegen.py) reproduces the build. Architecture selection and successful assembly do not measure device performance.
