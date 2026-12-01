/* specularaa */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* specular aa: roughness must grow when normal variance is high */
static double widen(double rough, double variance) {
    if (rough <= 0.0 || variance < 0.0) return -1.0;
    return sqrt(rough*rough + variance);
}
/* below a threshold the widening is unnecessary */
static int needs(double variance, double thresh) {
    if (thresh <= 0.0) return -1;
    return variance > thresh ? 1 : 0;
}
int main(void) {
    check("same", fabs(widen(0.2, 0.0) - 0.2) < 1e-9);
    check("wider", widen(0.2, 0.04) > 0.2);
    check("w_bad", widen(0.0, 0.1) < 0.0);
    check("needs", needs(0.1, 0.05) == 1);
    check("not", needs(0.01, 0.05) == 0);
    check("n_bad", needs(0.1, 0.0) == -1);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
