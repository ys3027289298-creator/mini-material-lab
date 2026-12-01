/* emissive */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* emissive: radiance scale and the clamp that avoids fireflies */
static double radiance(double color, double strength) {
    if (strength < 0.0) return -1.0;
    return color * strength;
}
static double clamp_firefly(double v, double cap) {
    if (cap <= 0.0) return -1.0;
    return v > cap ? cap : v;
}
int main(void) {
    check("rad", radiance(0.5, 2.0) == 1.0);
    check("zero", radiance(1.0, 0.0) == 0.0);
    check("r_bad", radiance(1.0, -1.0) < 0.0);
    check("clamp", clamp_firefly(100.0, 10.0) == 10.0);
    check("keep", clamp_firefly(1.0, 10.0) == 1.0);
    check("c_bad", clamp_firefly(1.0, 0.0) < 0.0);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
