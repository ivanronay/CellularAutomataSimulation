__kernel void game_of_life_update(
    __global const uchar* input,
    __global uchar* output,
    const int width,
    const int height)
{
    int x = get_global_id(0);
    int y = get_global_id(1);

    if (x >= width || y >= height) return;

    int current_idx = y * width + x;
    uchar current_state = input[current_idx];
    int alive_neighbors = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + width) % width;
            int ny = (y + dy + height) % height;
            
            if (input[ny * width + nx] == 255) {
                alive_neighbors++;
            }
        }
    }

    uchar next_state = 0;
    if (current_state == 255) {
        if (alive_neighbors == 2 || alive_neighbors == 3) next_state = 255;
    } else {
        if (alive_neighbors == 3) next_state = 255;
    }

    output[current_idx] = next_state;
}