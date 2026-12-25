#version 410 core
// A projected shutter interval in coordinates of the pane, in metres.
uniform vec3 eye;
uniform float focus;
in vec3 pos,velocity;
in float radius;
out vec2 local;
flat out vec3 profile;

vec2 projectDrop(vec3 p,float distanceToGlass) {
    vec2 origin=eye.yz-vec2(-1.8,.89);
    return mix(origin,p.yz,distanceToGlass/(distanceToGlass+p.x));
}
void main(){
    float d=max(.005,eye.x+3.32);
    float scale=d/(d+pos.x);
    // A short exposure. Trace back along the track so the leading edge
    // reaches the pane before the drop joins the water on the glass.
    vec2 end=projectDrop(pos,d);
    vec2 start=projectDrop(pos-.006*velocity,d);
    vec2 line=end-start;
    float len=max(.000001,length(line));
    vec2 along=line/len;
    vec2 crosswise=vec2(-along.y,along.x);
    float blur=focus>0.?abs(1./focus-1./(d+pos.x))*.00185*d:0.;
    float width=sqrt(pow(.00072,2.)+pow(radius*scale,2.)+blur*blur);
    vec2 side=vec2(gl_VertexID&1,gl_VertexID>>1);
    local=vec2((side.x*2.-1.)*width*1.8,mix(-1.8*width,len+1.8*width,side.y));
    vec2 q=start+crosswise*local.x+along*local.y;
    // Conserve projected area as streak length and focus change.
    float area=3.14159*radius*radius*scale*scale;
    profile=vec3(width,len,min(1.,area/(width*(len+width)*1.55)));
    gl_Position=vec4(q/vec2(1.,.8)-1.,0.,1.);
}
