#version 410 core
in vec3 pos,normal;
in vec2 tex;
uniform mat4 model;
uniform int offset;
uniform ivec2 size;
out vec3 P,N;
out vec2 uv;
void main(){
    int idx=gl_VertexID+offset;
    vec2 cell=vec2(idx%size.x,idx/size.x);
    gl_Position=vec4((cell+.5)/vec2(size)*2.-1.,0.,1.);
    gl_PointSize=1.;
    P=(model*vec4(pos,1.)).xyz;
    N=mat3(model)*normal;
    uv=tex;
}
