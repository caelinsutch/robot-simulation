#version 410 core
uniform float beamWeight;
in vec2 uv;
uniform sampler2D radiance,geometry;
uniform mat3 rays;
uniform vec3 eye;
uniform bool glazing;
uniform sampler2D exterior,mirror;
uniform bool sensor;
uniform bool daylight,indirect;
uniform sampler2D diffuse,baked;
uniform vec2 pixel;
out vec4 frag;
uniform sampler2D posX,posY,posZ,negX,negY,negZ;
uniform bool transfer,solar;
uniform vec3 grid;
uniform vec2 tiles;
uniform float spacing,fineSpacing,fineLayers;
uniform vec3 fineOrigin;
vec3 gatherField(vec2 xy,float z,vec3 n){
    vec2 st=(vec2(mod(z,tiles.x),floor(z/tiles.x))+xy)/tiles;
    vec3 x=n.x>0.?textureLod(posX,st,0.).rgb:textureLod(negX,st,0.).rgb;
    vec3 y=n.y>0.?textureLod(posY,st,0.).rgb:textureLod(negY,st,0.).rgb;
    vec3 b=n.z>0.?textureLod(posZ,st,0.).rgb:textureLod(negZ,st,0.).rgb;
    return n.x*n.x*x+n.y*n.y*y+n.z*n.z*b;
}
uniform sampler2D movingPoint,movingPigment,fixedPoint;
uniform mat4 sunVP;
uniform float area;
// Evaluate close reflectors directly. The 3D field handles the same
// integral outside this kernel and takes over gradually at its edge.
vec3 contactBounce(vec3 p,vec3 n){
    ivec2 size=textureSize(movingPoint,0);
    vec2 center=(sunVP*vec4(p,1.)).xy*.5+.5;
    ivec2 ij=ivec2(floor(center*vec2(size)));
    if(any(lessThan(ij,ivec2(-3)))||any(greaterThanEqual(ij,size+3)))return vec3(0.);
    vec3 sum=vec3(0.);
    for(int i=-3;i<=3;i++)for(int j=-3;j<=3;j++){
        ivec2 q=ij+ivec2(i,j);
        if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,size)))continue;
        vec4 patchP=texelFetch(movingPoint,q,0);
        if(patchP.x>=3.99)continue;
        vec3 delta=patchP.xyz-p;
        float d2=dot(delta,delta);
        float receiver=dot(n,delta);
        if(receiver<=.0005||d2>.0025)continue;
        if(patchP.x>=texelFetch(fixedPoint,q,0).x-.001)continue;
        vec4 pigment=texelFetch(movingPigment,q,0);
        vec2 st=vec2(patchP.w,pigment.w);
        float r2=dot(st,st);
        vec3 source=vec3(r2-1.,2.*st)/(1.+r2);
        float projected=max(0.,-dot(source,delta))*receiver;
        float fade=1.-smoothstep(.000625,.0025,d2);
        sum+=pigment.rgb*(projected*fade/(max(d2,1e-8)*(d2+area*.45)));
    }
    return sum*vec3(2.95,2.02,1.12)*beamWeight*area/3.14159265;
}
vec3 reflectedLight(vec3 p,vec3 n){
    vec3 coord=(p+n*(spacing*.04))/spacing+vec3(.5*grid.xy,0.);
    coord=clamp(coord,vec3(.5),grid-.5);
    vec2 xy=coord.xy/grid.xy;
    float z=coord.z-.5;
    vec3 sum=(solar?contactBounce(p,n):vec3(0.))+mix(gatherField(xy,floor(z),n),gatherField(xy,ceil(z),n),fract(z));
    vec3 fine=(p-fineOrigin)/fineSpacing+.04*n+vec3(grid.xy*.5,0.);
    if(all(greaterThanEqual(fine,vec3(.5)))&&all(lessThanEqual(fine,vec3(grid.xy,fineLayers)-.5))){
        xy=fine.xy/grid.xy;
        z=fine.z-.5+grid.z;
        sum+=mix(gatherField(xy,floor(z),n),gatherField(xy,ceil(z),n),fract(z));
    }
    return sum;
}
vec3 ray(vec2 st){return normalize(rays*vec3(st*2.-1.,1.));}
#include "exterior.glsl"
vec3 environment(vec3 r){
    vec3 hdr=panorama(r);
    if(!glazing||r.x>=-.001)return hdr*(daylight?3.6:1.);
    vec2 pane=(eye.yz+r.yz*((-3.32-eye.x)/r.x)-vec2(-1.8,.89))/vec2(2.,1.6);
    if(any(greaterThan(abs(pane-.5),vec2(.5))))return hdr*(daylight?3.6:1.);
    float footprint=1304.*max(length(rays[0])*2.*pixel.x,length(rays[1])*2.*pixel.y);
    vec3 outside=windowLight(r,hdr,footprint);
    return glass(r,pane,outside,footprint);
}
// Integrate visible angular intervals, near to far. A bright patch
// behind a nearer blocker can only contribute above its horizon.
vec3 localLight(vec3 c,vec4 g,vec3 p){
    vec4 response=texture(diffuse,uv);
    response.a=clamp((abs(response.a-.5)-.004)/.496,0.,1.);
    vec3 incoming=vec3(0.);
    float blocked=0.;
    float noise=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.005837))));
    float angle=noise*1.047198;
    vec2 dir=vec2(cos(angle),sin(angle));
    float pitch=2.*pixel.y*length(rays[1])*dot(p,rays[2]);
    float radius=min(210.,.42/max(.00001,pitch));
    for(int i=0;i<6;i++){
        dir=mat2(.5,.8660254,-.8660254,.5)*dir;
        float horizon=0.;
        for(int j=0;j<6;j++){
            float u=(float(j)+.25+.5*fract(noise*13.7+float(i)*.618))/6.;
            vec2 st=uv+dir*pixel*(1.2+radius*u*u*u);
            if(any(greaterThanEqual(abs(st-.5),vec2(.5))))break;
            vec4 sampleG=textureLod(geometry,st,0.);
            if(sampleG.w<=0.)continue;
            // Match the depth texel's centre, including on steep surfaces.
            vec2 center=(floor(st/pixel)+.5)*pixel;
            vec3 delta=ray(center)*sampleG.w-p;
            float dist=length(delta);
            vec3 l=delta/max(dist,.00001);
            float rise=dot(l,g.xyz)-.045-(.00035+g.w*.00038)/max(dist,.00001);
            float arc=clamp(rise*1.05,0.,1.)*(1.-smoothstep(.075,.48,dist));
            float visible=max(0.,arc-horizon);
            horizon=max(horizon,arc);
            float facing=clamp(-dot(sampleG.xyz,l)*2.,0.,1.);
            if(visible*facing>0. && indirect){
                vec3 source=textureLod(radiance,center,0.).rgb;
                // Moving sources already contribute to the directional field.
                // Keep only near-contact detail for the non-solar component.
                if(transfer){
                    float share=textureLod(diffuse,center,0.).a;
                    if(share<.5)source*=(share/.496)*(1.-smoothstep(.012,.08,dist));
                }
                incoming+=min(source,vec3(2.5))*visible*facing;
            }
        }
        blocked+=horizon;
    }
    return c*(1.-blocked*(.88/6.)*(1.-response.a))+response.rgb*incoming*(.72/6.);
}
// March the reflected ray in metres, rejecting samples behind the first visible surface.
vec3 reflection(vec3 p,vec3 dir,float gloss){
    vec3 projected=transpose(rays)*p;
    vec3 slope=transpose(rays)*dir;
    vec2 scale=vec2(.5/dot(rays[0],rays[0]),.5/dot(rays[1],rays[1]));
    float t=.036;
    for(int i=0;i<21;i++){
        vec3 h=projected+t*slope;
        if(h.z<.03)break;
        vec2 st=.5+scale*h.xy/h.z;
        vec2 edge=min(st,1.-st);
        if(min(edge.x,edge.y)<0.)break;
        float depth=textureLod(geometry,st,0.).w;
        float gap=length(p+t*dir)-depth;
        if(gap>0. && gap<.023+.18*t){
            float fade=smoothstep(0.,.115,min(edge.x,edge.y));
            return min(textureLod(radiance,st,2.2+min(3.,t*2.)).rgb,vec3(2.))*fade*gloss;
        }
        t=t*1.21+.014;
    }
    return vec3(0.);
}
vec3 film(vec3 x){
    x*=.84;
    return pow(clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.),vec3(.4545));
}
void main(){
    vec4 g=texture(geometry,uv);
    vec3 r=ray(uv);
    vec4 raw=textureLod(radiance,uv,0.);
    vec3 c=raw.rgb;
    if(g.w==0.)c=environment(r);
    else if(g.w>0.) {
        if(raw.a>0.) {
            float fresnel=pow(1.-clamp(dot(-r,g.xyz),0.,1.),3.);
            c+=reflection(r*g.w,reflect(r,g.xyz),raw.a*(.23+fresnel));
        }
        c=localLight(c,g,r*g.w);
        if(transfer){
            vec3 correction=texture(diffuse,uv).rgb*reflectedLight(eye+r*g.w,g.xyz);
            vec3 baseline=texture(baked,uv).rgb;
            c+=max(correction,-min(.8*c,2.*baseline*baseline));
        }
    }
    vec3 bloom=textureLod(radiance,uv,5.1).rgb*.55+textureLod(radiance,uv,6.4).rgb*.45;
    c+=max(bloom-.45,vec3(0.))*.112;
    // Fixed daylight white balance in linear space. Share it across eyes
    // and wrists so moving an arm cannot make exposure or tint pump.
    if(daylight)c*=vec3(.95,1.09,1.36);
    vec2 v=uv-.5;
    frag=vec4(film(c*(sensor?1.:1.-.54*dot(v,v))),1.);
}
