__kernel void game_of_life_update(
    __global const uchar* input,
    __global uchar* output,
    __local uchar* buffer,
    const int width,
    const int height)
{
    int x = get_global_id(0);
    int y = get_global_id(1);

    int lx = get_local_id(0);
    int ly = get_local_id(1);

    /*
    buffer is (lsizex) * (lsizey)

    buffer = 
    [p, p, p, p, p]
    [p, c, c, c, p]
    [p, c, c, c, p]
    [p, c, c, c, p]
    [p, p, p, p, p]
    
    where c is a cell that is being computed
    and p is a padding cell that is copied from the input
    */

    int lsizex = get_local_size(0) + 2;
    int lsizey = get_local_size(1) + 2;

    // copy overlapping cells
    buffer[(ly+1) * lsizex + (lx+1)] = input[(y%height) * width + x % width];

    // copy at the edges
    if(lx == 0 && y < height) {
        buffer[(ly+1) * lsizex] = input[y * width + (width + x - 1) % width];
    }

    if(lx == lsizex - 3 && y < height) {
        buffer[(ly+1) * lsizex + (lsizex - 1)] = input[y * width + (x + 1) % width];
    }

    if(ly == 0 && x < width) {
        buffer[lx + 1] = input[((height + y - 1) % height) * width + x];
    }

    if(ly == lsizey - 3 && x < width) {
        buffer[(lsizey - 1) * lsizex + (lx + 1)] = input[((y + 1) % height) * width + x];
    }

    // copy corners
    if(lx == 0 && ly == 0) {
        buffer[0] = input[((height + y - 1) % height) * width + (width + x - 1) % width];
    }

    if(lx == lsizex - 3 && ly == 0) {
        buffer[lsizex - 1] = input[((height + y - 1) % height) * width + (x + 1) % width];
    }

    if(lx == 0 && ly == lsizey - 3) {
        buffer[(lsizey - 1) * lsizex] = input[((y + 1) % height) * width + (width + x - 1) % width];
    }

    if(lx == lsizex - 3 && ly == lsizey - 3) {
        buffer[(lsizey - 1) * lsizex + (lsizex - 1)] = input[((y + 1) % height) * width + (x + 1) % width];
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    if (x >= width || y >= height) return;

    uchar current_state = buffer[(ly + 1) * lsizex + (lx + 1)];
    int alive_neighbors = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int ny = ly + dy + 1;
            int nx = lx + dx + 1;
            if (buffer[ny * lsizex + nx] == 255) {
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

    output[y * width + x] = next_state;
}

__kernel void render_texture(
    __global const uchar* input,
    __write_only image2d_t texture,
    int width,
    int height
){
    int x = get_global_id(0);
    int y = get_global_id(1);


    if(x >= width || y >= height) return;

    float val = input[y*width+x] ? 1.0f : 0.0f;
    write_imagef(texture, (int2)(x, y), (float4)(val, 0.0f, 0.0f, 1.0f));
}