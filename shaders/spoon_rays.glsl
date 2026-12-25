// Unit 13 is free during liquid rendering. See spoon_rays.hierarchy.
vec4 spoonData(int index){
    return texelFetch(cover,ivec2(index%512,index/512),0);
}

// Return the nearest intersection before the ceramic wall. All distances
// are in metres. Transform the ray once as the spoon moves between frames.
bool spoonHit(vec3 origin,vec3 ray,inout float limit,out vec3 face){
    mat3 rotation=mat3(teaspoonPose);
    vec3 p=(origin-teaspoonPose[3].xyz)*rotation;
    if(dot(p,p)>(.074+limit)*(.074+limit))return false;
    vec3 d=ray*rotation;
    vec3 inv=mix(vec3(-1.),vec3(1.),step(vec3(0.),d))/max(abs(d),vec3(1e-9));
    int index=0;
    int end=int(spoonData(0).w);
    int best=-1;
    vec2 bary=vec2(0.);
    while(index<end){
        vec4 lo=spoonData(index),hi=spoonData(index+1);
        vec3 a=(lo.xyz-p)*inv,b=(hi.xyz-p)*inv;
        vec3 enter=min(a,b),leave=max(a,b);
        float nearT=max(max(enter.x,enter.y),max(enter.z,0.));
        float farT=min(min(leave.x,leave.y),min(leave.z,limit));
        if(nearT>farT){
            index=int(lo.w);
            continue;
        }
        index+=2;
        for(int j=0;j<int(hi.w);j++,index+=6){
            vec3 v0=spoonData(index).xyz;
            vec3 e1=spoonData(index+1).xyz-v0;
            vec3 e2=spoonData(index+2).xyz-v0;
            vec3 h=cross(d,e2);
            float det=dot(e1,h);
            if(abs(det)<1e-13)continue;
            vec3 s=p-v0;
            float u=dot(s,h)/det;
            if(u<0.||u>1.)continue;
            vec3 q=cross(s,e1);
            float w=dot(d,q)/det;
            if(w<0.||u+w>1.)continue;
            float t=dot(e2,q)/det;
            if(t>.000003&&t<limit){
                limit=t;
                best=index+3;
                bary=vec2(u,w);
            }
        }
    }
    if(best<0)return false;
    vec3 normal=spoonData(best).xyz*(1.-bary.x-bary.y)
               +spoonData(best+1).xyz*bary.x+spoonData(best+2).xyz*bary.y;
    face=normalize(rotation*normal);
    if(dot(face,ray)>0.)face=-face;
    return true;
}
