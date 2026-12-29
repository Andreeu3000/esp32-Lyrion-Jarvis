#include "lyrion.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc,char**argv){
 if(argc!=3)return 2;
 FILE*f=fopen(argv[1],"rb"); if(!f)return 3;
 fseek(f,0,SEEK_END); long n=ftell(f); rewind(f);
 auto*b=(uint8_t*)malloc((size_t)n); if(!b)return 4;
 if(fread(b,1,(size_t)n,f)!=(size_t)n)return 5; fclose(f);
 OsoModel m{};
 if(!oso_init_from_buffer(&m,b,(size_t)n)){fprintf(stderr,"oso_init_from_buffer failed\n"); return 6;}
 int ids[512]; int count=oso_encode(&m,argv[2],0,ids,512);
 for(int i=0;i<count;i++)printf("%s%d",i?",":"",ids[i]);
 printf("\n"); oso_destroy(&m); return 0;
}