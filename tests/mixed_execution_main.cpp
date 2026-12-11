extern "C" int sequential_configuration(); extern "C" int parallel_configuration();
int main(){return sequential_configuration()==-5 && parallel_configuration()==0 ? 0 : 1;}
