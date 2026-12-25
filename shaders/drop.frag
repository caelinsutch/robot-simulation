#version 410 core
in vec2 q;
flat in vec3 shape;
out vec4 frag;
void main(){
    vec2 p=q;
    p.x+=.12*sin(2.*q.y+shape.x);
    p.x*=1.+(.09+.23*shape.y)*q.y;
    float d=length(p)+.048*sin(5.*p.x+shape.x)*sin(6.*p.y);
    float a=1.-smoothstep(.79,1.19,d);
    if(a<.005)discard;
    // Store premultiplied slope and edge darkening. Mips preserve the
    // coverage of droplets too small to resolve in the head camera.
    frag=vec4(.5+.5*clamp(p,vec2(-1.),vec2(1.)),smoothstep(.54,1.,d),1.)*a;
}
