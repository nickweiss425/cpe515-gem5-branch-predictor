#include <stdint.h>
#include <stdio.h>

#define N 5000000
volatile int sink = 0;

int arr[N];
static uint32_t lcg_rand(uint32_t *state)
{
    *state = (*state * 1664525u) + 1013904223u;
    return *state;
}

int main(void)
{
    uint32_t rng = 12345;

    for (int i = 0; i < N; i++) {
        arr[i] = (int)(lcg_rand(&rng) & 0xffff);
    }

    // Bubble-sort-like branch-heavy workload.
    for (int pass = 0; pass < 50; pass++) {
        for (int i = 0; i < N - 1; i++) {
            if (arr[i] > arr[i + 1]) {
                int tmp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = tmp;
                sink++;
            } else {
                sink--;
            }
        }
    }

    printf("sink=%d arr0=%d\n", sink, arr[0]);
    return 0;
}
