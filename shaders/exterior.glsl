uniform sampler2D sky;
uniform float cloudCover;
#ifdef RAIN_GLASS
uniform float showerRate;
vec3 throughMist(vec3 color,float metres){
    // Estimate loss of contrast beyond the resolved drops. Nearby roofs
    // remain distinct when the hills disappear behind the shower.
    vec3 veil=daylight?vec3(.52,.567,.59):vec3(.037,.039,.057);
    float transmission=exp(-.00048*showerRate*metres);
    return mix(veil,color,transmission);
}
#endif
// Calibrated in pixels of the existing 4096 x 2048 lat-long window crop.
// Directions use a single optical center for both day and evening.
const vec2 raster=vec2(4096.,2048.);
vec2 address(vec3 dir){
    return raster*(.5+vec2(atan(dir.y,-dir.x),2.*atan(dir.z,length(dir.xy)))/3.14159265);
}
vec2 planeAddress(vec3 r,vec3 delta,vec2 normal,float distanceToPlane){
    float facing=max(.001,dot(r.xy,normal));
    // Equivalent to intersecting and projecting back into the source,
    // without a division when the view approaches a grazing angle.
    return address(r*(distanceToPlane-dot(delta.xy,normal))+delta*facing);
}
vec3 cityColor(vec2 p,float lod){
    return (exp2(textureLod(exterior,p/raster,lod).rgb*12.)-1.)/64.;
}
float ramp(float x,float a,float b){return clamp((x-a)/(b-a),0.,1.);}
float roofLine(float x){
    // Leading roof ridge and the parapet below the mast.
    float left=919.+9.*ramp(x,1340.,1670.)+25.*ramp(x,1670.,2022.);
    float right=953.-37.*ramp(x,2022.,2350.)+11.*ramp(x,2350.,2510.)
               +22.*ramp(x,2510.,2800.)+30.*ramp(x,2800.,3200.);
    return x<2022.?left:right;
}
float officeTop(float x){
    float h=x<1503.?1415.:1446.;
    if(x>1768.)h=1446.+19.*ramp(x,1768.,1781.)+25.*ramp(x,1781.,1868.)
                      +15.*ramp(x,1868.,1880.)-9.*ramp(x,1880.,1981.);
    return h;
}
float officeMask(vec2 p){
    return min(min(p.x-1341.,1981.-p.x),officeTop(p.x)-p.y);
}
float mastWidth(float y){
    return mix(11.3,7.5,smoothstep(1746.,1752.,y))-1.6*ramp(y,1760.,2020.);
}
float mastX(float y){return 2131.-1.95*ramp(y,1000.,1550.)-.5*ramp(y,1550.,1970.);}
float mastMask(vec2 p){
    float d=mastWidth(p.y)-abs(p.x-mastX(p.y));
    // Cable loop hanging on the pole.
    vec2 cable=(p-vec2(2134.,1038.))/vec2(15.7,40.);
    return max(d,15.*(1.-length(cable)));
}
vec3 behindMast(vec2 p,float lod){
    // These narrow disocclusions were hidden from the source camera.
    // Continue each adjacent surface across the pole in angular space.
    float margin=2.+exp2(lod);
    float w=mastWidth(p.y)+margin+8.*(1.-smoothstep(35.,49.,abs(p.y-1038.)));
    float center=mastX(p.y)+2.*(1.-smoothstep(35.,49.,abs(p.y-1038.)));
    float x=p.x-center;
    if(abs(x)>=w)return cityColor(p,lod);
    float ext=w-abs(x);
    vec3 left=cityColor(vec2(center-w-.35*ext,p.y),lod);
    vec3 right=cityColor(vec2(center+w+.35*ext,p.y),lod);
    return mix(left,right,smoothstep(-w,w,x));
}
vec3 skyline(vec3 ray,vec3 fallback,float footprint){
    vec3 delta=eye-vec3(-2.1,-.8,1.69);
    float lod=max(0.,log2(footprint));
    float aa=max(.72,.58*footprint);
    vec2 distant=address(ray);
    // The skyline stays at infinity, with a little travel on the lower streets.
    vec2 street=planeAddress(ray,delta,vec2(-1.,0.),185.);
    vec2 farUV=mix(street,distant,smoothstep(1100.,1190.,distant.y));
    vec2 office=planeAddress(ray,delta,vec2(-.952,-.306),34.);
    vec2 deck=planeAddress(ray,delta,vec2(-.94,-.341),12.);
    // Let the distant peripheral buildings join the rest of the panorama.
    float center=smoothstep(720.,1280.,distant.x)*(1.-smoothstep(2690.,3300.,distant.x));
    deck=mix(street,deck,center);
    float parapet=roofLine(deck.x)-deck.y;
    float nearMask=max(parapet,mastMask(deck));
    float nearCover=smoothstep(-aa,aa,nearMask);
    float fade=1.-smoothstep(.43,.495,max(abs(distant.x/4096.-.5),abs(distant.y/2048.-.5)));
    vec3 color=cityColor(deck,lod);
    if(nearCover<1.){
        // Extend facade texture just below the roof and beyond its silhouette.
        // Never pull foreground pole or railing pixels into an uncovered gap.
        vec2 bg=farUV;
        float top=officeTop(bg.x);
        if(officeMask(bg)>-2.){
            if(bg.y>top-42.)bg.y=top+4.+.35*max(0.,top-bg.y);
            else if(bg.x>1700.)bg.x=1985.+min(116.,1981.-bg.x);
            else bg.x=1335.-min(120.,bg.x-1341.);
        }
        float limit=roofLine(bg.x)+3.;
        bg.y=limit+abs(bg.y-limit);
        vec3 city=behindMast(bg,lod);
#ifdef RAIN_GLASS
        city=throughMist(city,mix(180.,970.,smoothstep(1090.,1350.,distant.y)));
#endif
        float cover=smoothstep(-aa,aa,officeMask(office));
        if(cover>0.){
            float low=roofLine(office.x)+5.;
            office.y=low+abs(office.y-low);
            vec3 building=cityColor(office,lod);
#ifdef RAIN_GLASS
            building=throughMist(building,34.);
#endif
            city=mix(city,building,cover);
        }
        color=mix(city,color,nearCover);
    }
    return mix(fallback,color,fade);
}

vec3 panorama(vec3 r){
    float yaw=atan(r.y,-r.x)/6.283185;
    float pitch=asin(clamp(r.z,-1.,1.))/3.141593;
    vec2 st=vec2(yaw,pitch)+.5;
    return textureLod(sky,st,.35).rgb;
}

vec3 windowLight(vec3 r,vec3 hdr,float footprint){
    vec3 city=skyline(r,hdr,footprint);
    if(daylight&&cloudCover>0.){
        // The source is a single sunny panorama. Compress bright roofs
        // and neutralise the sky more than the nearby painted facades.
        float luma=dot(city,vec3(.213,.715,.072));
        float high=smoothstep(.035,.28,r.z);
        float skyMask=high*smoothstep(.35,1.6,luma);
        vec3 muted=mix(city,vec3(luma),.21+.64*skyMask);
        muted=muted*vec3(.64,.71,.78)+vec3(.043,.055,.07)*(.43+high);
        muted=mix(muted,vec3(1.12,1.12,1.04),.76*skyMask);
        float blue=smoothstep(.05,.36,(city.b-city.r)/(.01+luma));
        muted=mix(muted,vec3(1.22,1.21,1.15),blue*smoothstep(.19,.38,r.z)*.79);
        city=mix(city,muted,cloudCover);
    }
    return city*(daylight?3.65:1.)*vec3(.958,.986,1.);
}

// Thin layer of dust caught by the seals and a few dried droplets.
// All coordinates are metres on the glass, including the pixel filter.
float residue(vec2 p,float px){
    vec2 d=abs(p-vec2(1.,.8));
    vec2 edge=min(d-vec2(.043,.041),vec2(.932,.747)-d);
    float border=max(0.,min(edge.x,edge.y));
    float film=.033*exp(-border*65.)*(.75+.25*sin(78.*p.x+42.*p.y));
    vec2 cell=p*27.;
    vec3 h=fract(floor(cell).xyx*vec3(.1031,.1030,.0973));
    h+=dot(h,h.yzx+33.33);
    h=fract((h.xxy+h.yzz)*h.zyx);
    float radius=.0006+.002*h.z;
    float dist=length((fract(cell)-.2-.6*h.xy)/27.);
    float blur=max(.00024,.55*px);
    float spot=1.-smoothstep(radius-blur,radius+blur,dist);
    float rim=1.-smoothstep(.00015,.00045+blur,abs(dist-radius));
    return film+smoothstep(.72,.95,h.x)*(.027*spot+.07*rim*.00045/blur)
            *min(1.,radius/blur);
}
#ifdef RAIN_GLASS
uniform sampler2D beads,shower;
uniform bool raining;
vec3 wetView(vec3 r,vec2 pane,vec3 outside,float footprint,float nt){
    // Integrate the projected track before refraction by surface water.
    float density=texture(shower,pane).r;
    vec3 glint=daylight?vec3(2.17,2.38,2.65):vec3(.25,.30,.4);
    outside=mix(outside,glint,1.-exp(-density*1.8));
    // Travel to the outer face of the glass before sampling the water.
    vec2 st=pane+.005*r.yz/(nt*vec2(2.,1.6));
    vec4 drop=texture(beads,st);
    if(drop.a<.003)return outside;
    vec2 slope=drop.xy/drop.a*2.-1.;
    float edge=drop.z/drop.a;
    vec3 normal=normalize(vec3(-sqrt(max(.04,1.-dot(slope,slope))),slope));
    vec3 inWater=refract(r,vec3(1,0,0),1./1.333);
    vec3 ray=refract(inWater,-normal,1.333);
    // Past the critical angle, reflect the outside hemisphere at the rim.
    bool internal=dot(ray,ray)<.1;
    if(internal)ray=reflect(inWater,-normal);
    float lod=clamp(footprint*19.,5.,65.);
    vec3 lens=windowLight(ray,panorama(ray),lod);
    if(internal)lens*=.18;
    float highlight=pow(max(0.,dot(normal,normalize(vec3(-.57,-.18,-.8)))),19.);
    lens=lens*(1.-.58*edge)+vec3(.86,.94,1.)*highlight*(daylight?2.4:.17);
    return mix(outside,lens,drop.a);
}
#endif
vec3 glass(vec3 r,vec2 pane,vec3 outside,float footprint){
    // Unpolarized Fresnel reflection from a 5 mm soda-lime sheet.
    float n=1.52;
    float ci=-r.x;
    float nt=sqrt(n*n-dot(r.yz,r.yz));
    float rs=(ci-nt)/(ci+nt);
    float rp=(n*n*ci-nt)/(n*n*ci+nt);
    float f=.5*(rs*rs+rp*rp);
    vec2 size=vec2(2.,1.6);
#ifdef RAIN_GLASS
    if(raining)outside=wetView(r,pane,outside,footprint,nt);
#endif
    vec3 transmitted=outside*(1.-f)/(1.+f);
    vec3 reflected=vec3(0.);
#ifndef TRANSMISSION_ONLY
    vec2 shift=.010*r.yz/nt/size;
    vec3 front=textureLod(mirror,pane,0.).rgb;
    vec3 rear=textureLod(mirror,pane+shift,0.).rgb;
    reflected=f*(front+rear*(1.-f)/(1.+f));
#endif
    float px=footprint/1304.*abs(eye.x+3.32)/ci;
    return mix(transmitted+reflected,vec3(daylight?.92:.095),residue(pane*size,px));
}
