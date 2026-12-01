/* thinfilm */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* thin film: optical path difference and constructive wavelengths */
static double opd(double thickness, double n) {
    if (thickness < 0.0 || n <= 0.0) return -1.0;
    return 2.0 * thickness * n;
}
/* constructive when the opd is a half-integer multiple of wavelength */
static int constructive(double opd_v, double lambda, double order) {
    if (lambda <= 0.0 || order < 0.0) return -1;
    double d = fabs(opd_v / lambda - (order + 0.5));
    return d < 0.05 ? 1 : 0;
}
int main(void) {
    check("opd", fabs(opd(100.0, 1.33) - 266.0) < 1e-9);
    check("thicker_more", opd(200.0, 1.33) > opd(100.0, 1.33));
    check("o_bad", opd(-1.0, 1.33) < 0.0);
    check("cons", constructive(250.0, 500.0, 0.0) == 1);
    check("dest", constructive(500.0, 500.0, 0.0) == 0);
    check("c_bad", constructive(1.0, 0.0, 0.0) == -1);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
