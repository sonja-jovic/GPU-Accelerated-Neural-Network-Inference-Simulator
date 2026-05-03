__kernel void relu_activate(__global float* data, int size) {
    int i = get_global_id(0);
    if (i < size)
        data[i] = data[i] > 0.0f ? data[i] : 0.0f;
}