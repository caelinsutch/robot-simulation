#version 410 core
in vec2 uv;
uniform sampler2D source,geometry;
uniform vec2 pixel;
uniform float focus;
out vec4 frag;
void main(){
    float depth=abs(texture(geometry,uv).w);
    if(depth==0.)depth=1e5; // Uncovered samples see the distant panorama.
    float defocus=focus<=0.?0.:abs(1./max(depth,.1)-1./focus);
    float radius=.89+min(3.6,defocus*2.4);
    vec3 c=texture(source,uv).rgb;
    float weight=1.;
    vec2 d=vec2(.81,.586);
    for(int i=0;i<12;i++){
        d=mat2(-.737,.676,-.676,-.737)*d;
        vec2 t=uv+d*pixel*radius*sqrt((float(i)+.5)/12.);
        float z=abs(texture(geometry,t).w);
        if(z==0.)z=1e5;
        float w=1.-.94*smoothstep(.18,.8,abs(depth-z))*smoothstep(1.,2.,radius);
        c+=texture(source,t).rgb*w;
        weight+=w;
    }
    frag=vec4(c/weight,1.);
}
