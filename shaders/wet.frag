#version 410 core
in vec3 point;
uniform sampler2D exterior,mirror;
uniform vec3 eye;
uniform bool daylight;
uniform float focus;
layout(location=0) out vec4 lit;
layout(location=1) out vec4 geom;
layout(location=2) out vec4 diffuse;
layout(location=3) out vec4 baked;
#define RAIN_GLASS
#include "exterior.glsl"
void main(){
    // Glazing fills uncovered background only, including at recessed seals.
    gl_FragDepth=.9999999;
    vec3 r=normalize(point-eye);
    float footprint=max(.5,1304.*max(length(dFdx(r)),length(dFdy(r))));
    vec2 pane=(point.yz-vec2(-1.8,.89))/vec2(2.,1.6);
    // Defocus the city separately from the nearby glass. Robot cameras
    // keep their fixed sharp optics (focus == 0).
    float blur=focus>0.?max(0.,1./focus-.45)*3.5:0.;
    vec3 outside=windowLight(r,panorama(r),footprint*sqrt(1.+blur*blur));
    lit=vec4(glass(r,pane,outside,footprint),0.);
    // A negative depth marks an already lit background pixel.
    geom=vec4(1.,0.,0.,-length(point-eye));
    diffuse=baked=vec4(0.);
}
