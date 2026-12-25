// World metres. The sheared projection stores y-.14x and z+.335x.
// A circular light source projects to an ellipse in this frame.
vec2 sunOffset(vec2 d){
    const vec2 shear=vec2(.14,-.335);
    return .00465*1.06394*(d+.4845*dot(d,shear)*shear)/vec2(2.2,1.84);
}

// Compare at the centre of the actual fetched texel. Using the requested
// UV biases the result by up to half a texel times the receiver slope.
float separation(vec2 uv,vec3 q,vec2 slope){
    vec2 size=vec2(textureSize(blockers,0));
    vec2 center=(floor(uv*size)+.5)/size;
    float x=mix(solarSplit,4.,textureLod(blockers,uv,0.).x);
    return q.z+dot(center-q.xy,slope)-x;
}

float sunAt(vec3 point,vec3 face,vec3 s){
    vec2 uv=(sunVP*vec4(point,1.)).xy*.5+.5;
    if(any(greaterThan(abs(uv-.5),vec2(.49))))return 0.;
    vec3 q=vec3(uv,point.x);
    float dist=max(0.,point.x+3.29);
    float incidence=dot(face,s);
    vec2 slope=face.yz*vec2(2.2,1.84)/max(.085,1.06394*incidence);
    float bias=.00032+.00009/max(.08,incidence);
    float ref=clamp((point.x+4.-bias)/(4.+solarSplit),0.,.99999);
    const mat2 turn=mat2(-.737369,.675490,-.675490,-.737369);
    // The aperture is static. Only search for blockers on the room side.
    vec2 d=vec2(1.,0.);
    float count=0.,sum=0.;
    for(int i=0;i<12;i++){
        vec2 off=sunOffset(d)*dist*float(i)/12.;
        float gap=separation(uv+off,q,slope);
        if(gap>bias){
            sum+=gap;
            count+=1.;
        }
        d=turn*d;
    }
    float local=sum/max(count,1.);
    float light=0.;
    // Pair samples by direction. A near edge masks just the corresponding
    // part of the sun that made it through the glazing bars.
    d=vec2(.8,.6);
    for(int i=0;i<64;i++){
        vec2 ray=sunOffset(d)*sqrt((float(i)+.5)/64.);
        float pane=textureLod(aperture,vec3(uv+ray*dist,ref),0.);
        vec2 offset=ray*max(.078,local);
        light+=pane*step(separation(uv+offset,q,slope),bias);
        d=turn*d;
    }
    return light/64.;
}

float sunlightCoverage(vec3 face,vec3 s){
    return sunAt(P,face,s);
}

vec3 sunLight(vec3 face){
    vec3 s=normalize(vec3(-1.,-.14,.335));
    float nl=max(dot(n,s),0.);
    if(nl<=0.)return vec3(0.);
    float visible=sunlightCoverage(face,s);
    if(upholstered())return textileResponse(s)*nl*vec3(2.95,2.02,1.12)*visible;
    float spec=pow(max(0.,dot(n,normalize(s+v))),rough);
    return ((finishID!=0||material==21)?coatedSurface(s,.035):(base+.047*spec)*nl)*vec3(2.95,2.02,1.12)*visible;
}
