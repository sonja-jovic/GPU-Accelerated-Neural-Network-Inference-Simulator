#define TILE_SIZE 16

__kernel void matmul_tiled(__global const float* A,
                            __global const float* B,
                            __global float* C,
                            int N) {
    __local float tileA[TILE_SIZE][TILE_SIZE];
    __local float tileB[TILE_SIZE][TILE_SIZE];

    int row = get_global_id(0);
    int col = get_global_id(1);
    int localRow = get_local_id(0);
    int localCol = get_local_id(1);

    float sum = 0.0f;

    for (int t = 0; t < N / TILE_SIZE; t++) {
        tileA[localRow][localCol] = A[row * N + t * TILE_SIZE + localCol];
        tileB[localRow][localCol] = B[(t * TILE_SIZE + localRow) * N + col];
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < TILE_SIZE; k++)
            sum += tileA[localRow][k] * tileB[k][localCol];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    C[row * N + col] = sum;
}