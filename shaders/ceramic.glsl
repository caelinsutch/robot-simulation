// A positive half-width identifies a pressed tile. Remaining pieces are
// mortar, end trims, the silicone bead, light channels and diffusers.
uniform vec4 strips[2];
void backsplash(inout float h,vec3 face){
    vec2 p=P.xz;
    float px=length(fwidth(p));
    float pores=paperNoise(p*935.)*(1.-smoothstep(.00044,.0019,px));
    if(uv.y<0.){
        if(uv.y> -1.5){
            n=face;
            base=vec3(.207,.182,.148)*(.94+.27*pores+.18*paperNoise(p*131.));
            rough=6.;
            h=.00021*pores;
        }else if(uv.y> -2.5||uv.y< -3.5&&uv.y> -4.5){
            base=vec3(.235,.183,.112)*(.94+.16*pores);
            rough=172.;
        }else{
            base=vec3(.56,.51,.437);
            rough=69.;
        }
        return;
    }
    float row=floor((P.z-.945)/.132);
    vec2 q=p-vec2(uv.x,1.011+row*.132);
    vec2 edge=vec2(uv.y,.0645)-abs(q);
    float dist=min(edge.x,edge.y);
    vec3 id=vec3(floor(uv.x*1000.+.5),row,17.);
    float kiln=grain(id)-.5;
    float tint=grain(id+13.)-.5;
    float glaze=paperNoise(p*vec2(19.,25.)+kiln*32.);
    float ripple=paperNoise(p*85.);
    // Millimetres of denser glaze in the shallow trough inside the rolled lip.
    float pool=exp(-pow(abs(dist-.0047+.0016*ripple)*256.,2.));
    float lip=1.-smoothstep(.0007,.0031,dist);
    float pit=smoothstep(.325,.47,pores+.075*ripple);
    base=vec3(.485,.539,.46)*(1.+.17*kiln+.081*glaze+.027*ripple);
    base+=tint*vec3(.057,.018,-.035);
    base*=1.-pool*vec3(.171,.094,.101)-.13*lip-.19*pit;
    base*=.83+.17*smoothstep(.945,1.006,P.z);
    rough=178.+54.*kiln+32.*glaze;
    // Use the actual face plane across the broad face and smooth normals at the arris.
    n=normalize(mix(face,n,lip));
    h=.00084*glaze+.000095*ripple-.000053*pit-.00016*pool;
    // Mineral spray by the sink, amber spatters closer to the cooktop.
    vec4 mark=marks[2];
    if(mark.w<=0.||P.z>1.32)return;
    float sink=exp(-pow(abs(P.x-.233)*3.6,2.));
    float oil=exp(-pow(abs(P.x-2.23)*2.7,2.));
    float density=(sink+oil)*exp(-max(P.z-.94,0.)*6.);
    vec2 cells=p*57.+mark.xy*49.;
    vec2 cell=floor(cells);
    float seed=grain(vec3(cell,31.));
    vec2 center=vec2(grain(vec3(cell,41.)),grain(vec3(cell,57.)));
    vec2 delta=(fract(cells)-.5-(center-.5)*.60)/57.;
    delta.y*=.57+.57*center.x;
    float r=.00045+.0022*center.y*center.y;
    float d=length(delta);
    float cover=step(seed,.39*density*mark.w)*min(1.,r/max(.0001,px));
    float drop=(1.-smoothstep(.54*r,r+px*.63,d))*cover;
    float tide=(1.-smoothstep(0.,.00031+.54*px,abs(d-r)))*cover;
    base=mix(base,vec3(.87,.804,.72),sink*(.54*tide+.14*drop));
    base*=1.-oil*vec3(.23,.52,.82)*(.46*tide+.62*drop);
    rough=mix(rough,31.,drop);
    h+=.00020*drop+.000096*tide;
}

vec3 stripReflection(vec3 ray,float width){
    vec3 spec=vec3(0.);
    if(taskLights&&ray.z>.025){
        // Finite, frosted strips reflected in the irregular surface.
        for(int i=0;i<2;i++){
            vec4 strip=strips[i];
            float t=(strip.w-P.z)/ray.z;
            if(t<=0.)continue;
            vec2 hit=P.xy+ray.xy*t;
            float dx=max(0.,max(strip.x-hit.x,hit.x-strip.y));
            float dy=(strip.z-hit.y)*ray.z;
            float blur=.012+width*t;
            float lobe=exp(-(dx*dx+dy*dy)/(blur*blur));
            spec+=vec3(6.2,4.72,3.25)*(daylight?.39:1.)*lobe*min(1.,.017/blur);
        }
    }
    return spec;
}
uniform bool tileMirror;
vec3 glazed(vec3 diffuseLight){
    vec3 ray=reflect(-v,n);
    float cosine=clamp(dot(n,v),0.,1.);
    float fresnel=.042+.76*pow(1.-cosine,5.);
    vec3 spec;
    if(tileMirror&&n.y<-.72){
        // Project the reflected ray onto the depth of the first visible
        // object. A close mug stays sharp while distant windows soften.
        vec2 span=vec2(5.,.672);
        vec2 st=(P.xz-vec2(-1.85,.94))/span;
        float depth=max(.002,textureLod(cloth,st,0.).a);
        float distanceEye=max(.005,2.912-eye.y);
        float lever=distanceEye*depth/(distanceEye+depth);
        vec2 slope=ray.xz/max(.13,-ray.y)+v.xz/max(.13,-v.y);
        vec2 q=st+lever*slope/span;
        float blur=lever*mix(.156,.039,smoothstep(32.,210.,rough));
        float lod=clamp(log2(max(1.,400.*blur)),0.,6.);
        vec2 stretch=normalize(v.xz+vec2(.00001,0.))*blur*min(2.7,1./max(.1,cosine)-1.)/span;
        spec=.5*textureLod(cloth,q,lod).rgb;
        spec+=.25*(textureLod(cloth,q+stretch,lod).rgb+textureLod(cloth,q-stretch,lod).rgb);
        // Strongly rolled edges can look past the captured rectangle.
        // Fade to the local probe instead of stretching its last texel.
        vec2 margin=min(q,1.-q)*span;
        float fade=1.-smoothstep(0.,.012+blur*.4,min(margin.x,margin.y));
        if(fade>0.)spec=mix(spec,roomReflection(ray,3.35)+stripReflection(ray,.045),fade);
    }else spec=roomReflection(ray,3.35)+stripReflection(ray,.045);
    return mix(diffuseLight,spec,fresnel);
}

// Fitted covers touch the tile along the raised perimeter.
uniform vec3 outletCenters;
float plateShadow(){
    vec2 p=abs(P.xz-vec2(0.,1.275));
    if(p.y>.13)return 1.;
    float x=min(abs(P.x-outletCenters.x),abs(P.x-outletCenters.z))-.035;
    x=min(x,abs(P.x-outletCenters.y)-.058);
    vec2 d=vec2(x,p.y-.057);
    float gap=max(0.,length(max(d+.003,0.))-.003);
    return 1.-.54*exp(-390.*gap)-.17*exp(-78.*gap);
}
// Millimetre-scale stamped legends. Fade below one projected stroke.
float raisedLegend(vec2 q,float px,bool reset){
    vec2 pen=q/vec2(1.88,1.)+vec2(reset?2.5:2.,0.);
    int i=int(floor(pen.x));
    if(i<0||i>=(reset?5:4))return 0.;
    vec2 p=vec2((fract(pen.x)-.5)*1.88,pen.y);
    vec2 d=abs(p);
    float top=length(vec2(max(d.x-.57,0.),p.y-.83));
    float mid=length(vec2(max(d.x-.57,0.),p.y));
    float bot=length(vec2(max(d.x-.57,0.),p.y+.83));
    float left=length(vec2(p.x+.57,max(d.y-.83,0.)));
    float line;
    if((!reset&&i==0)||i==(reset?4:3)) // T
        line=min(top,length(vec2(p.x,max(d.y-.83,0.))));
    else if(i==2){ // S
        float side=length(vec2(p.x+sign(p.y)*.57,max(d.y-.83,0.)));
        line=min(min(top,mid),min(bot,side));
    }else if(i==0){ // R
        float bowl=length(vec2(p.x-.57,max(abs(p.y-.415)-.415,0.)));
        float leg=length(p-vec2(.57,-.83)*clamp(dot(p,vec2(.57,-.83)),0.,1.));
        line=min(min(left,top),min(mid,min(leg,bowl)));
    }else line=min(min(top,mid),min(bot,left)); // E
    return (1.-smoothstep(.07,.15+px*.49,line))*min(1.,.21/px);
}
void wallFitting(inout float h){
    float grit=grain3(P*1650.);
    float oil=paperNoise(P.xz*86.);
    vec2 mm=rest.xz*1000.;
    float px=max(.04,.45*length(fwidth(mm)));
    int part=int(uv.x+.5);
    base=vec3(.659,.609,.507)*(1.+.06*grit+.025*oil);
    h=.000025*grit;
    rough=84.;
    if(part==1||part==6){
        base=vec3(.012,.009,.006);
        rough=12.;
    }else if(part==3){
        base*=.33;
    }else if(part==4){
        bool reset=uv.y>0.;
        vec2 q=mm+vec2(abs(P.x-outletCenters.y)<.058?23.:0.,1.-2.39*uv.y);
        float ink=raisedLegend(q,px,reset);
        base*=(reset?.92:.72)*(1.-.74*ink);
        h+=.00012*ink;
    }else if(part==5){
        // Slightly burnished thumb patch, with smudges that follow the rocker.
        float thumb=exp(-dot(mm*vec2(.099,.075),mm*vec2(.099,.075)));
        float trace=thumb*marks[2].w*(.54+.58*oil);
        base*=1.-vec3(.107,.143,.18)*trace;
        rough+=85.*thumb-46.*trace;
        h-=.00044*pow(min(1.,abs(mm.x)/15.),2.);
    }else if(part==8){
        base*=.23;
        rough=35.;
    }else if(part==7){
        vec2 q=vec2(mm.x-uv.y,abs(mm.y)-48.);
        float angle=1.47+.21*sin(P.x*51.+sign(mm.y)*3.8);
        float cut=abs(dot(q,vec2(cos(angle),sin(angle))));
        float slot=(1.-smoothstep(.14,.29+px,cut))*min(1.,.49/px);
        base*=1.-.87*slot;
        h-=.00048*slot;
        rough=166.;
    }else if(part==0){
        vec2 d=abs(mm)-vec2(17.,34.);
        if(abs(P.x-outletCenters.y)<.058)d.x=abs(abs(mm.x)-23.)-17.;
        base*=1.-.43*exp(-length(max(d,0.))*.54);
        h-=.00024*pow(abs(mm.y)/57.,2.);
    }
}
