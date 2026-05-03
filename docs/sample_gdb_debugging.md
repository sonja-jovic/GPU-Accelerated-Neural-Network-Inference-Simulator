## (gdb) run
Starting program: C:\Users\sonja\Downloads\Projects\matmul\build\matmul.exe
[New Thread 15776.0x300c]
[New Thread 15776.0x3dd8]
[New Thread 15776.0x1f2c]

Thread 1 hit Breakpoint 1, matmul_naive_cpu (
    A=std::vector of length 262144, capacity 262144 = {...},
    B=std::vector of length 262144, capacity 262144 = {...},
    C=std::vector of length 262144, capacity 262144 = {...}, N=512)
    at C:\Users\sonja\Downloads\Projects\matmul\src\cpu_matmul.cpp:8
8               for (int j = 0; j < N; j++) {

## (gdb) list
3       void matmul_naive_cpu(const std::vector<float>& A,
4                             const std::vector<float>& B,
5                             std::vector<float>& C,
6                             int N) {
7           for (int i = 0; i < N; i++)
8               for (int j = 0; j < N; j++) {
9                   float sum = 0.0f;
10                  for (int k = 0; k < N; k++)
11                      sum += A[i * N + k] * B[k * N + j];
12                  C[i * N + j] = sum;

## (gdb) print i
$1 = 0

## (gdb) print j
$2 = 613687200

## (gdb) print k
No symbol "k" in current context.

## (gdb) print A[0]
$3 = (const __gnu_cxx::__alloc_traits<std::allocator<float>, float>::value_type &) @0xe42040: 1

## (gdb) print sum
No symbol "sum" in current context.

## (gdb) next
9                   float sum = 0.0f;

## (gdb) continue
Continuing.

Thread 1 hit Breakpoint 1, matmul_naive_cpu (
    A=std::vector of length 262144, capacity 262144 = {...},
    B=std::vector of length 262144, capacity 262144 = {...},
    C=std::vector of length 262144, capacity 262144 = {...}, N=512)
    at C:\Users\sonja\Downloads\Projects\matmul\src\cpu_matmul.cpp:8
8               for (int j = 0; j < N; j++) {

## (gdb) next
[New Thread 15776.0x3964]
9                   float sum = 0.0f;

## (gdb) next
10                  for (int k = 0; k < N; k++)

## (gdb) print sum
$4 = 0

## (gdb) print k
$5 = 512

## (gdb) next
11                      sum += A[i * N + k] * B[k * N + j];

## (gdb) print sum
$6 = 0

## (gdb) next

Thread 5 received signal SIGINT, Interrupt.
[Switching to Thread 15776.0x3964]
0x00007ffabf37cece in KERNELBASE!CtrlRoutine ()
   from C:\WINDOWS\System32\KernelBase.dll

## (gdb) print sum
No symbol "sum" in current context.

## (gdb) next
Single stepping until exit from function KERNELBASE!CtrlRoutine,
which has no line number information.

Thread 1 received signal SIGTRAP, Trace/breakpoint trap.
[Switching to Thread 15776.0x4208]
0x00007ff649561ad6 in matmul_naive_cpu (
    A=std::vector of length 262144, capacity 262144 = {...},
    B=std::vector of length 262144, capacity 262144 = {...},
    C=std::vector of length 262144, capacity 262144 = {...}, N=512)
    at C:\Users\sonja\Downloads\Projects\matmul\src\cpu_matmul.cpp:11
11                      sum += A[i * N + k] * B[k * N + j];

## (gdb) print sum
$7 = 0

## (gdb) next
[New Thread 15776.0x3c20]
[Thread 15776.0x3964 exited with code 0]
10                  for (int k = 0; k < N; k++)

## (gdb) print sum
$8 = 2

## (gdb) next

Thread 6 received signal SIGINT, Interrupt.
[Switching to Thread 15776.0x3c20]
0x00007ffabf37cece in KERNELBASE!CtrlRoutine ()
   from C:\WINDOWS\System32\KernelBase.dll

## (gdb) print sum
No symbol "sum" in current context.

## (gdb) next
Single stepping until exit from function KERNELBASE!CtrlRoutine,
which has no line number information.
[Thread 15776.0x3c20 exited with code 0]

Thread 1 received signal SIGTRAP, Trace/breakpoint trap.
[Switching to Thread 15776.0x4208]
0x00007ff649561b20 in matmul_naive_cpu (
    A=std::vector of length 262144, capacity 262144 = {...},
    B=std::vector of length 262144, capacity 262144 = {...},
    C=std::vector of length 262144, capacity 262144 = {...}, N=512)
    at C:\Users\sonja\Downloads\Projects\matmul\src\cpu_matmul.cpp:10
10                  for (int k = 0; k < N; k++)

## (gdb) print sum
$9 = 2

## (gdb) next
11                      sum += A[i * N + k] * B[k * N + j];

## (gdb) print sum
$10 = 2