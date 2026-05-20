#include <stdio.h>

#define N 5000000
volatile int sink = 0;

int main(void)
{
    for (int i = 0; i < N; i++) {
        int x = i & 15;

        if (x < 8) {
            sink += 1;

            if (x < 4) {
                sink += 2;
            } else {
                sink -= 2;
            }
        } else {
            sink -= 1;

            if (x < 12) {
                sink += 3;
            } else {
                sink -= 3;
            }
        }
    }

    printf("sink=%d\n", sink);
    return 0;
}
