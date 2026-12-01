/* subsurface */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* subsurface: light diffuses with depth; thin parts glow */
static double transmit(double depth, double mfp) {
    if (depth < 0.0 || mfp <= 0.0) return -1.0;
    return exp(-depth / mfp);
}
/* the profile blur radius grows with mean free path */
static double blur(double mfp, double scale) {
    if (mfp <= 0.0 || scale <= 0.0) return -1.0;
    return mfp * scale;
}
int main(void) {
    check("thin", transmit(0.01, 0.1) > 0.8);
    check("thick", transmit(10.0, 0.1) < 0.01);
    check("t_bad", transmit(-1.0, 0.1) < 0.0);
    check("blur", blur(0.1, 3.0) > 0.0);
    check("larger_mfp_more_blur", blur(0.2, 3.0) > blur(0.1, 3.0));
    check("b_bad", blur(0.0, 3.0) < 0.0);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
