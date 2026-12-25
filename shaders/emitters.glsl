// Both the visible material pass and the mesh samples call these emitters.
// Each supplies its own BRDF through illuminate() and its own visibility.
vec3 roomFixtures(float key,float dining,float paper){
    vec3 warm=vec3(1.,.57,.285);
    vec3 lights=illuminate(vec3(1.55,-2.4,2.65),vec3(.72,.71,.81),.195)*mix(.08,1.,key);
    lights+=illuminate(vec3(1.45,1.76,2.71),vec3(1.,.57,.31)*1.79,.49)*mix(.04,1.,dining);
    lights+=illuminate(vec3(-1.48,1.91,2.77),warm*1.6,1.8)*mix(.2,1.,dining);
    if(paper>0.){
        lights+=illuminate(vec3(-3.04,1.58,1.475),warm*3.3,6.1)*paper;
        lights+=illuminate(vec3(-3.04,1.58,1.065),warm*2.75,6.1)*paper;
    }
    return lights;
}
uniform vec4 taskSources[16];
uniform bool taskLights;
uniform sampler2D drapeDepth;
// Approximate the footprint of one segment of the diffuser. Keep the
// filter narrow perpendicular to the channel. Use the local receiver plane
// to avoid darkening sloped surfaces with their own depth samples.
float stripShadow(int i,vec3 l,vec2 offset){
    vec2 origin=vec2(240*(i%4),680+240*(i/4));
    float width=min(.037,.0078/l.z);
    vec3 dir=l/l.z;
    float angle=dot(dir,n);
    float sum=0.;
    for(int k=-3;k<=3;k++){
        vec2 uv=clamp(.5+offset+vec2(float(k)*width/3.,.005*sin(float(k)*2.4)),vec2(.003),vec2(.997));
        ivec2 pixel=ivec2(origin+240.*uv);
        vec2 actual=(vec2(pixel)+.5-origin)/240.-.5;
        float raw=texelFetch(drapeDepth,pixel,0).r;
        float blocker=1./mix(1./.035,1./1.1,raw);
        float receiver=l.z*angle/max(.05,angle-3.*dot(actual-offset,n.xy));
        float gap=min(receiver,l.z+.055)-blocker;
        sum+=1.-smoothstep(.004,.045,gap);
    }
    return sum/7.;
}
vec3 stripLight(){
    if(!taskLights||P.y<1.95||P.z<.71||P.z>1.706)return vec3(0.);
    float sum=0.;
    for(int i=0;i<16;i++){
        vec3 l=taskSources[i].xyz-P;
        if(l.z<.035||dot(n,l)<=0.)continue;
        vec2 offset=-l.xy/(3.*l.z);
        float radius=max(abs(offset.x),abs(offset.y));
        if(radius>1.35)continue;
        float d2=dot(l,l);
        float outflow=l.z*dot(n,l)*taskSources[i].w;
        float shade=1.;
        if(radius<.495)shade=mix(stripShadow(i,l,offset),1.,smoothstep(.39,.495,radius));
        sum+=shade*(1.-smoothstep(.65,1.35,radius))*outflow/((d2+.018)*(d2+.018));
    }
    return vec3(.39,.296,.207)*sum*smoothstep(1.95,2.25,P.y)*smoothstep(.71,.93,P.z);
}
vec3 nightWindow(float visibility){
    return illuminate(vec3(-3.05,-.78,1.88),vec3(.44,.66,1.26),.92)*mix(.06,1.,visibility);
}

// Perspective views from eight points in the clear opening. A receiver
// plane comparison avoids self-shadowing where light skims the tabletop.
uniform vec3 skySources[8],skyColor[2];
uniform vec3 skyCone;
float skyVisible(int i,vec3 delta,vec3 face){
    float x=delta.x;
    if(x<=skyCone.y)return 1.;
    vec2 q=delta.yz/(2.*skyCone.x*x)+.5;
    float extent=max(abs(q.x-.5),abs(q.y-.5));
    if(extent>=.498)return 1.;
    vec2 tiles=vec2(4.,2.);
    vec2 size=vec2(textureSize(map1,0))/tiles;
    vec2 tile=vec2(i%4,i/4);
    vec2 texel=q*size-.5;
    vec2 w=fract(texel);
    float visible=0.;
    for(int j=0;j<4;j++){
        vec2 d=vec2(j%2,j/2);
        vec2 sampleUV=(floor(texel)+d+.5)/size;
        vec3 dir=vec3(1.,(sampleUV-.5)*(2.*skyCone.x));
        float depth=min(x+.07,dot(delta,face)/min(-.001,dot(dir,face)));
        float z=(1.-skyCone.y/max(skyCone.y,depth-.002))/(1.-skyCone.y/skyCone.z);
        vec2 weight=mix(1.-w,w,d);
        visible+=weight.x*weight.y*textureLod(map1,vec3((tile+sampleUV)/tiles,z),0.);
    }
    return mix(visible,1.,smoothstep(.44,.498,extent));
}
uniform float curtainClosure;
vec3 skyIntegral(vec3 face,bool clothLight){
    vec3 sum=vec3(0.);
    for(int i=0;i<8;i++){
        vec3 d=P-skySources[i];
        float projected=-dot(face,d)*max(d.x,0.);
        if(projected<=0.)continue;
        float d2=dot(d,d);
        float weight=.4*projected/(3.14159265*(d2+.1273)*(d2+.1273));
        // Cool open sky above the transom, softer light from nearby roofs below.
        vec3 color=skyColor[i/4];
        // Project this half-metre sky tile onto the curtain plane.
        float t=clamp(.18/d.x,0.,1.);
        float y=skySources[i].y+t*d.y+.8;
        float radius=max(.001,.25*(1.-t));
        float halfGap=1.01*(1.-curtainClosure);
        float clear=clamp((min(y+radius,halfGap)-max(y-radius,-halfGap))/(2.*radius),0.,1.);
        if(d.x>.18)color*=mix(vec3(.32,.267,.206),vec3(1.),clear);
#ifdef UPHOLSTERY_SHEEN
        if(clothLight)color*=textileResponse(-d*inversesqrt(d2));
#endif
        sum+=color*weight*skyVisible(i,d,face);
    }
    return sum;
}
vec3 skyFrom(vec3 face){return skyIntegral(face,false);}
vec3 skyIrradiance(){return skyFrom(n);}
