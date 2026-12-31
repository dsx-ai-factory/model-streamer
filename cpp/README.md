### Build
Use the following command:
```
bazel build //...:*
```

### Test
Use the following command:
```
bazel test //...:*
```

### Lint
Use the following command:
```
cpplint --recursive .
```

### C API example
[`streamer/api/examples/hello_streamer`](streamer/api/examples/hello_streamer) reads a file through the public C API
(`runai_file_streamer_*`) in a few ranges and checks the bytes against `fread`. Build and test it with:
```
bazel test //streamer/api:hello_streamer_test --config=$(uname -m)
```
