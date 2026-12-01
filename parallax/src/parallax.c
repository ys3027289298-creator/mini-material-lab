/* parallax */
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <stdio.h>
#include <math.h>
static int failures=0;
static void check(const char*n,int ok){printf("%s=%d\n",n,ok?1:0);if(!ok)failures++;}

/* parallax: offset scales with view angle and depth */
static double offset(double height, double tan_view, double depth_scale) {
    if (height < 0.0 || depth_scale <= 0.0) return -1.0;
    return height * tan_view / depth_scale;
}
/* the offset must stay inside one tile or it samples the wrong region */
static int valid(double off, double tile) {
    if (tile <= 0.0) return -1;
    return fabs(off) <= tile * 0.5 ? 1 : 0;
}
int main(void) {
    check("off", fabs(offset(0.1, 1.0, 1.0) - 0.1) < 1e-9);
    check("steeper_more", offset(0.1, 2.0, 1.0) > offset(0.1, 1.0, 1.0));
    check("o_bad", offset(-1.0, 1.0, 1.0) < 0.0);
    check("ok", valid(0.1, 1.0) == 1);
    check("wrap", valid(0.9, 1.0) == 0);
    check("v_bad", valid(0.1, 0.0) == -1);

    printf("all_ok=%d\n", failures==0);
    return failures==0?0:1;
}
