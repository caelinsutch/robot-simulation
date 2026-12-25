#version 410 core
// Through the glass from the virtual pupil behind a reflector.
// Geometry in front of the opening already owns depth in this view.
in vec3 point;
uniform sampler2D exterior;
uniform vec3 eye;
uniform bool daylight;
uniform vec4 mirrorDepth;
out vec4 frag;
#define TRANSMISSION_ONLY
#define RAIN_GLASS
#include "exterior.glsl"
void main(){
    vec3 r=normalize(point-eye);
    float footprint=max(.5,1304.*max(length(dFdx(r)),length(dFdy(r))));
    vec2 pane=(point.yz-vec2(-1.8,.89))/vec2(2.,1.6);
    vec3 outside=windowLight(r,panorama(r),footprint);
    frag=vec4(glass(r,pane,outside,footprint),dot(mirrorDepth,vec4(point,1.)));
}
