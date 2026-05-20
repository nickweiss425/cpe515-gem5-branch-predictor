#include <stdio.h>

#define N 5000000
volatile int sink = 0;

int main(void)
{
    for (int i = 0; i < N; i++) {
        if (i < N - 1) {
            sink += 1;
        } else {
            sink -= 1;
        }
    }

    for (int i = 0; i < N; i++) {
        if ((i % 100) != 0) {
            sink += 2;
        } else {
            sink -= 2;
        }
    }

    printf("sink=%d\n", sink);
    return 0;
}
