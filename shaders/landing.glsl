// The globe and six patches of the back wall share the cloth depth atlas.
uniform mat4 hallVP[7];
uniform ivec4 hallTiles[7];
uniform vec3 hallSources[7],hallPower[6];
uniform vec2 hallRange;
uniform float hallOpening;
uniform bool hallBounce;
uniform float hallGain;
float hallDepth(int index,vec2 texel){
    ivec4 tile=hallTiles[index];
    ivec2 ij=clamp(ivec2(texel),ivec2(0),tile.zw-1);
    float z=texelFetch(drapeDepth,tile.xy+ij,0).r;
    return 1./mix(1./hallRange.x,1./hallRange.y,z);
}
float hallVisible(int i,vec3 ray,float facing){
    vec4 clip=hallVP[i]*vec4(P,1.);
    if(clip.w<=hallRange.x || clip.w>hallRange.y)return 0.;
    float size=float(hallTiles[i].z);
    vec2 st=clip.xy/clip.w*.5+.5;
    float margin=min(min(st.x,st.y),min(1.-st.x,1.-st.y));
    if(margin<=0.)return 0.;
    vec2 pixel=st*size;
    // Solve the local tangent plane at the centre of each sampled texel.
    mat4 mt=transpose(hallVP[i]);
    vec2 slope=vec2(dot(mt[0].xyz,n)/dot(mt[0].xyz,mt[0].xyz),
                    dot(mt[1].xyz,n)/dot(mt[1].xyz,mt[1].xyz));
    slope*=2.*clip.w/(size*facing);
    mat2 rotate=mat2(-.73737,.67549,-.67549,-.73737);
    vec2 a=vec2(1.,0.);
    // Search in light space for average blocker distance before filtering.
    float radius=1.28;
    if(i==0){
        float nearest=0.,count=0.;
        for(int j=0;j<13;j++){
            vec2 sampleAt=floor(pixel+17.*a*sqrt(float(j)/13.))+.5;
            float blocker=hallDepth(i,sampleAt);
            float z=clip.w/clamp(1.-dot(slope,sampleAt-pixel),.9,1.15);
            if(blocker<z-.009){
                nearest+=blocker;
                count+=1.;
            }
            a=rotate*a;
        }
        if(count>0.){
            float distance=nearest/count;
            radius=clamp(.098*size/(2.*1.38)*(1./distance-1./clip.w),1.28,28.);
        }
    }
    float sum=0.;
    int samples=i==0?24:6;
    for(int j=0;j<samples;j++){
        vec2 q=floor(pixel+radius*a*sqrt((float(j)+.5)/float(samples)))+.5;
        float z=clip.w/clamp(1.-dot(slope,q-pixel),.9,1.15);
        float gap=z-hallDepth(i,q);
        sum+=1.-smoothstep(.002,.009,gap);
        a=rotate*a;
    }
    return smoothstep(0.,.052,margin)*sum/float(samples);
}
vec3 landingSpill(){
    if(hallOpening<=.003||P.x<1.05||P.x>3.54||abs(P.y-.89)>2.28||P.z>2.35||hallGain<=0.)return vec3(0.);
    vec3 sum=vec3(0.);
    for(int i=0;i<7;i++){
        if(i>0&&!hallBounce)break;
        vec3 ray=hallSources[i]-P;
        float facing=dot(n,ray);
        if(facing<=.001||ray.x<.01)continue;
        float d2=dot(ray,ray);
        float visibility=hallVisible(i,ray,facing);
        if(i==0)sum+=vec3(1.55,1.01,.57)*visibility*facing/(sqrt(d2)*(.42+d2));
        else sum+=hallPower[i-1]*visibility*facing*ray.x/((d2+.12)*(d2+.12));
    }
    // Subpixel light leaks through the jamb must not light the whole room.
    float closed=smoothstep(.003,.034,hallOpening);
    return hallGain*sum*closed*smoothstep(1.05,1.94,P.x);
}
