#version 410 core
in vec2 local;
flat in vec3 profile;
out float density;
void main(){
    vec2 gap=local-vec2(0.,clamp(local.y,0.,profile.y));
    density=profile.z*exp(-1.5*dot(gap,gap)/(profile.x*profile.x));
}
