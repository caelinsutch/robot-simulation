// Filtered normal field in the mesh frame. The existing material-detail
// slot is free on rigid robot links. Its tiles contain adjacent Z slices.
uniform mat4 model;
uniform vec4 edgeGrid;
uniform vec3 edgeTile;
vec4 edgeSlice(vec2 cell,float z){
    vec2 tile=vec2(mod(z,edgeTile.z),floor(z/edgeTile.z));
    return textureLod(detail,(tile*edgeTile.xy+cell+.5)/vec2(textureSize(detail,0)),0.);
}
float easedEdges(){
    if(edgeGrid.w<=0.)return 0.;
    vec3 coord=(rest-edgeGrid.xyz)/edgeGrid.w;
    vec4 avg=mix(edgeSlice(coord.xy,floor(coord.z)),edgeSlice(coord.xy,ceil(coord.z)),fract(coord.z));
    vec3 rounded=mat3(model)*(2.*avg.rgb-1.);
    float consistent=dot(n,rounded);
    // Reject opposing walls and thin sheets. The aluminium tip bore
    // keeps its authored sharp inner silhouette.
    float weight=smoothstep(.12,.58,consistent);
    float footprint=max(length(dFdx(rest)),length(dFdy(rest)));
    weight*=1.-smoothstep(1.2,4.,footprint/edgeGrid.w);
    n=normalize(mix(n,rounded,weight*(finishID==2?.66:.94)));
    return weight*smoothstep(.012,.27,avg.a);
}
float grain3(vec3 p){
    vec3 i=floor(p),f=fract(p);
    f=f*f*(3.-2.*f);
    vec3 x=vec3(1,0,0),y=x.yxz,z=x.yzx;
    return mix(mix(mix(grain(i),grain(i+x),f.x),mix(grain(i+y),grain(i+x+y),f.x),f.y),
               mix(mix(grain(i+z),grain(i+x+z),f.x),mix(grain(i+y+z),grain(i+x+y+z),f.x),f.y),f.z)-.5;
}
float surfaceRelief(out float mottling){
    // Pitch and relief are in metres. Fade out frequencies above the
    // pixel footprint before differentiating the height signal.
    float pixel=max(length(dFdx(rest)),length(dFdy(rest)));
    mottling=grain3(rest*218.)*(1.-smoothstep(.001,.004,pixel));
    float pores=grain3(rest*2050.)*(1.-smoothstep(.00013,.0005,pixel));
    float fine=grain3(rest*5850.)*(1.-smoothstep(.00005,.00016,pixel));
    if(finishID==3)return .000071*pores+.000021*fine+.000033*mottling;
    if(finishID==5){
        float layer=rest.x*4780.+mottling*.14;
        float ridge=cos(layer*6.283)*(1.-smoothstep(.2,.58,fwidth(layer)));
        return .000010*ridge+.000019*pores+.000006*fine;
    }
    if(finishID==2||finishID==7){
        float brush=grain3(rest*vec3(5190.,6150.,152.))*(1.-smoothstep(.00006,.00028,pixel));
        return .000008*brush+.000005*pores;
    }
    if(finishID==4||finishID==8)return 0.;
    return (finishID==6?.000034:.000014)*pores+.000007*fine;
}

// Drawer coordinates in metres. The slide changes only Y so XZ identifies
// the fitting even at full extension. Keep permanent wear separate from dirt.
void paintedFront(out float h,out float sheen){
    vec2 id=floor(model[3].xz*10.+.5);
    float face=smoothstep(.04,.65,-n.y);
    // Continue across the returns in the depth direction. Projected face
    // coordinates alone collapse a whole 38 mm return to a single line.
    vec2 p=uv+id*.093+(P.y-model[3].y)*n.xz;
    float px=max(.00006,max(length(dFdx(uv)),length(dFdy(uv))));
    vec2 edge=vec2(.301,.128)-abs(uv);
    float inset=min(edge.x,edge.y);
    float recess=exp(-abs(inset-.036)*490.);
    float mount=length(vec2(abs(uv.x)-.099,uv.y-.044));
    float rub=exp(-length(vec2(uv.x*7.,(uv.y-.043)*30.)));
    float fine=paperNoise(p*730.)*(1.-smoothstep(.00042,.0016,px));
    float cloud=paperNoise(p*19.)+.52*paperNoise(p*55.);
    // Brush along each rail, across the panel and vertically on stiles.
    vec2 grainPos=edge.x<.031?p.yx:p;
    float stroke=paperNoise(grainPos*vec2(11.,270.));
    float nick=paperNoise(p*132.)+.55*fine+.24*cloud;
    float ridge=min(abs(inset-.0015),abs(inset-.0305));
    float scuff=face*(1.-smoothstep(.0003,.002+px,ridge))*min(1.,.002/px);
    float chip=scuff*smoothstep(.29,.54,nick);
    base*=1.+.095*stroke+.11*cloud+.055*fine-.28*face*recess
          -.58*face*exp(-max(0.,mount-.010)*176.)+.055*rub+.14*scuff;
    base=mix(base,vec3(.23,.145,.068),chip*.65);
    h=.000038*fine+.000062*stroke-.00024*chip;
    sheen=.21*rub+.09*cloud;

    // Broken fingertip arcs under the grip, stretched by a downward swipe.
    vec2 seed=id+floor(marks[2].xy*713.);
    float phase=grain(vec3(seed,1.));
    vec2 q=uv-vec2(.105*(phase-.5),.015+.032*(grain(vec3(seed,5.))-.5));
    q.y+=q.x*(phase-.5)*.64;
    float finger=clamp(floor(q.x/.019+.5),-1.,2.);
    float rnd=grain(vec3(seed,finger+12.));
    q-=vec2(.019*finger,.009*rnd-.004*finger*finger);
    q.x+=q.y*(rnd-.5)*.45;
    float pad=length(q/vec2(.008,.012+.013*rnd))+.27*cloud;
    float ridgePhase=length(q*vec2(1.,.72)+vec2(.002,.005))/.00052;
    float oil=(1.-smoothstep(.33,1.16,pad))*(.72+.51*fine+.39*cloud+
               .23*cos(6.283*ridgePhase)*(1.-smoothstep(.14,.28,px*1000.)));
    float dirt=marks[3].w*smoothstep(.12,.58,grain(vec3(seed,4.)));
    oil*=dirt*face;
    base*=1.-.36*oil;
    sheen+=.74*oil;

    // Sporadic runs down the paint with a mineral rim at the trailing bead.
    float splash=0.;
    for(int j=0;j<3;j++){
        vec3 key=vec3(seed,35.+float(j));
        float r=grain(key);
        float len=.006+.093*r*r;
        float y=uv.y-(.088-.067*grain(key+5.)-len);
        float x=uv.x-(phase-.5)*.38-.087*(grain(key+8.)-.5);
        x+=.0017*paperNoise(vec2(uv.y*49.,r*32.));
        float radius=.0011+.0016*grain(key+9.);
        float dist=length(vec2(x,y-clamp(y,0.,len)))-radius*(1.-.68*smoothstep(0.,.008,y));
        float halo=1.-smoothstep(.00012,.00058+px,abs(dist));
        splash+=min(1.,.001/px)*(.6+cloud*.38+fine*.39)*
                (.6*halo+.23*(1.-smoothstep(-px,px,dist)));
    }
    splash*=face*marks[2].w*smoothstep(.24,.76,grain(vec3(seed,8.)));
    base+=vec3(.037,.039,.034)*splash;
    sheen-=.26*splash;
    h+=.000043*splash;
    sheen=clamp(sheen,0.,1.);
    rough=43.+97.*sheen;
}

// Each door uses a separate cut for both stiles, both rails and the field.
// Door index lives in the integer part of the packed local coordinate.
vec2 cabinetCut(){
    float id=floor(uv.x+.5);
    vec2 p=uv-vec2(id,0.);
    if(uv.y>1.)return p.yx*.91+id*.31;
    vec2 edge=vec2(.277,.444)-abs(p);
    bool rail=edge.x>.073 && edge.y<.074;
    float part=edge.x<=.073?sign(p.x):rail?2.*sign(p.y):0.;
    vec2 st=rail?p:p.yx;
    return st*.91+fract(vec2(.317,.713)*id+part*vec2(.644,.291)+.5);
}

void cabinetOil(out float h,out float sheen){
    float id=floor(uv.x+.5);
    vec2 p=uv-vec2(id,0.);
    vec2 edge=vec2(.277,.444)-abs(p);
    float inset=min(edge.x,edge.y);
    float px=max(.00008,max(length(dFdx(p)),length(dFdy(p))));
    if(uv.y>1.){h=0.;sheen=.1;base*=vec3(1.34,1.10,.90);return;}
    float joint=edge.y<.074?abs(edge.x-.073):1.;
    float seam=min(joint,abs(inset-.074));
    float shadow=exp(-max(inset-.074,0.)*176.)*smoothstep(.070,.074,inset);
    float gap=(1.-smoothstep(.0002,.0007+px,seam))*min(1.,.001/px);
    float cloud=paperNoise(p*68.+id);
    float worn=(1.-smoothstep(.0004,.003+px,inset))*min(1.,.003/px);
    float side=1.-2.*mod(id,2.);
    vec2 grip=p-vec2(side*.226,-.276);
    float collar=length(vec2(grip.x,abs(grip.y)-.081));
    float mount=exp(-max(0.,collar-.011)*219.);
    base*=vec3(1.34,1.10,.90)*(1.+.09*cloud-.38*shadow-.53*gap-.58*mount+.23*worn);
    // A short oily swipe left at thumb height.
    vec2 seed=marks[2].xy*283.+id;
    vec2 q=grip-vec2(side*(.019+.011*grain(vec3(seed,2.))),.081*(grain(vec3(seed,7.))-.5));
    q.x+=q.y*side*.23;
    float smear=1.-smoothstep(.26,1.22,length(q/vec2(.011,.026))+.31*cloud);
    smear*=marks[3].w*(.66+.47*paperNoise(p*423.));
    base*=1.-.32*smear;
    sheen=clamp(.12+.14*cloud+.78*smear,0.,1.);
    rough+=sheen*78.;
    h=-.00023*gap+.000021*cloud;
}
