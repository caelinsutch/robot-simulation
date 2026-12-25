#version 410 core
in vec3 P,N;
in vec2 uv;
uniform sampler2D albedo,fixedLamp,movingLamp;
uniform sampler2DShadow map0,map1,map2;
uniform mat4 light0,light1,light2;
uniform vec3 color;
uniform float area,skyWeight,fixtureWeight;
uniform bool daylight;
layout(location=0) out vec4 point;
layout(location=1) out vec4 direction;
layout(location=2) out vec4 power;
vec3 n;
float visible(mat4 light,sampler2DShadow depths){
    vec4 h=light*vec4(P+.006*n,1.);
    vec3 q=.5+.5*h.xyz/h.w;
    if(h.w<=0.||q.z>1.)return .65;
    float coverage=1.-smoothstep(.31,.49,max(abs(q.x-.5),abs(q.y-.5)));
    return mix(.65,textureLod(depths,q-vec3(0.,0.,.00016),0.),coverage);
}
float lamp(){
    vec3 d=P+.006*n-vec3(-3.04,1.58,1.27);
    vec3 a=abs(d);
    float z=max(max(a.x,a.y),a.z);
    if(z<.2||z>5.95)return 1.;
    int i=z==a.x?0:z==a.y?1:2;
    vec3 q=i==0?d.yzx:i==1?d.zxy:d;
    vec2 tile=vec2(float(i),step(q.z,0.));
    vec2 t=(tile+.5+.4*q.xy*vec2(1.,sign(q.z))/z)/vec2(3.,2.);
    float depth=min(textureLod(fixedLamp,t,0.).x,textureLod(movingLamp,t,0.).x);
    return smoothstep(-.035,.012,1./mix(1./.18,1./6.,depth)-z);
}
vec3 illuminate(vec3 source,vec3 strength,float fall){
    vec3 l=source-P;
    return strength*max(0.,dot(n,normalize(l)))/(1.+dot(l,l)*fall);
}
#include "emitters.glsl"
void main(){
    if(dot(N,N)<1e-9)discard;
    n=normalize(N);
    float window=daylight?1.:visible(light1,map1);
    vec3 lights=roomFixtures(visible(light0,map0),visible(light2,map2),mix(.11,1.,lamp()))+stripLight()+landingSpill();
    if(daylight)lights*=.39;
    vec3 sky=daylight?skyIrradiance():nightWindow(window);
    vec4 dye=textureLod(albedo,uv,2.);
    if(dye.a<.5)discard;
    vec3 rgb=pow(max(dye.rgb/dye.a*color,vec3(0.)),vec3(2.2));
    point=vec4(P,1.);
    direction=vec4(n,1.);
    power=vec4((fixtureWeight*lights+skyWeight*sky)*rgb*area/3.14159265,1.);
}
