#version 410 core
// Sun's view of a diffuse reflector. Geometric normals retain the
// silhouette of the simulated cloth without adding weave-scale noise.
in vec3 P;
in vec2 uv;
uniform sampler2D albedo;
uniform vec3 color;
uniform bool rug;
layout(location=0) out vec4 position;
layout(location=1) out vec4 reflector;

void main(){
    vec3 normal=normalize(cross(dFdy(P),dFdx(P)));
    vec4 dye=texture(albedo,uv);
    if(dye.a<.5)discard;
    vec3 rgb=pow(max(dye.rgb/dye.a*color,vec3(0.)),vec3(2.2));
    if(rug && uv.x<0.)rgb=-uv.x*vec3(.67,.547,.384);
    // Only the hemisphere facing the sun is visible here. Encode
    // the unit vector with a stereographic projection from +X.
    vec2 axis=normal.yz/(1.-normal.x);
    position=vec4(P,axis.x);
    reflector=vec4(min(rgb,vec3(.9)),axis.y);
}
