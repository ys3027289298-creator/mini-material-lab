/* aniso */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* anisotropic: highlight width differs along and across the grain */
static double spec(double cos_h, double rough_par, double rough_perp, double t_dot_h) {
    if (rough_par <= 0.0 || rough_perp <= 0.0) return -1.0;
    double a = (1.0 - cos_h) / rough_par;   /* peak at n.h == 1 */
    double b = t_dot_h / rough_perp;
    return exp(-(a*a + b*b));
}
/* an isotropic material is the special case rough_par == rough_perp */
static int isotropic(double rp, double rq) {
    return fabs(rp - rq) < 1e-9 ? 1 : 0;
}
int main(void) {
    check("peak", spec(1.0, 1.0, 1.0, 0.0) == 1.0);
    check("falls", spec(0.5, 0.2, 0.2, 0.0) < 1.0);
    check("bad", spec(1.0, 0.0, 1.0, 0.0) < 0.0);
    check("iso", isotropic(0.3, 0.3) == 1);
    check("aniso", isotropic(0.3, 0.1) == 0);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
