#version 410 core
uniform mat4 vp;
out vec3 point;
void main(){
    vec2 pane=vec2(gl_VertexID&1,gl_VertexID>>1);
    point=vec3(-3.32,vec2(-1.8,.89)+pane*vec2(2.,1.6));
    gl_Position=vp*vec4(point,1.);
}
