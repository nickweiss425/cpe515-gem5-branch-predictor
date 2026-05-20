#include <stdio.h>

#define N 5000000
volatile int sink = 0;

int main(void)
{
    int a = 0;
    int b = 0;

    for (int i = 0; i < N; i++) {
        if ((i & 7) < 4) {
            a = 1;
        } else {
            a = 0;
        }

        if ((i & 3) == 0) {
            b = 1;
        } else {
            b = 0;
        }

        // This branch is correlated with the previous two branches.
        if (a ^ b) {
            sink += 3;
        } else {
            sink -= 3;
        }
    }

    printf("sink=%d\n", sink);
    return 0;
}
