#version 410 core
in vec4 bead;
in float phase;
out vec2 q;
flat out vec3 shape;
void main(){
    vec2 v=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;
    float moving=smoothstep(0.,550.,bead.w);
    float stretch=1.+moving*1.25+.11*sin(phase);
    vec2 axis=vec2(inversesqrt(stretch),stretch);
    q=v*1.48;
    vec2 p=bead.xy+bead.z*q*axis;
    gl_Position=vec4(p/vec2(1000.,800.)-1.,0.,1.);
    shape=vec3(phase,moving,bead.z);
}
