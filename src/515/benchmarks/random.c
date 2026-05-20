#include <stdint.h>
#include <stdio.h>

#define N 5000000
volatile int sink = 0;

static uint32_t lcg_rand(uint32_t *state)
{
    *state = (*state * 1664525u) + 1013904223u;
    return *state;
}

int main(void)
{
    uint32_t rng = 12345;

    for (int i = 0; i < N; i++) {
        uint32_t x = lcg_rand(&rng);

        if (x & 1) {
            sink += 1;
        } else {
            sink -= 1;
        }
    }

    printf("sink=%d\n", sink);
    return 0;
}
