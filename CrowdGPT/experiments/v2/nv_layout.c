#include <immintrin.h>
#include <stdint.h>
#include <string.h>
// Split each byte's two sign bits, or all four nibble bit positions.
void transform(uint8_t *p,size_t n,int mode,int undo){
 const uint64_t mask=0x8888888888888888ULL;
 uint8_t buf[65536];
 for(size_t start=0;start<n;start+=sizeof buf){
  size_t len=n-start<sizeof buf?n-start:sizeof buf;
  uint8_t *a=p+start;
  memcpy(buf,a,len);
  for(size_t i=0;i<len;i+=8){
   uint64_t w=0;
   if(!undo) memcpy(&w,buf+i,8);
   if(mode==1){
    size_t pos=len/4+i/8*6;
    if(undo){
     uint64_t m=0; uint16_t s;
     memcpy(&m,buf+pos,6); memcpy(&s,buf+i/4,2);
     w=_pdep_u64(m,~mask)|_pdep_u64(s,mask);
    }else{
     uint64_t m=_pext_u64(w,~mask);uint16_t s=_pext_u64(w,mask);
     memcpy(a+pos,&m,6);memcpy(a+i/4,&s,2);
    }
   }else{
    for(int j=0;j<4;j++){
     size_t pos=len/4*j+i/4;
     uint16_t bits;
     if(undo){memcpy(&bits,buf+pos,2);w|=_pdep_u64(bits,mask>>j);}
     else{bits=_pext_u64(w,mask>>j);memcpy(a+pos,&bits,2);}
    }
   }
   if(undo) memcpy(a+i,&w,8);
  }
 }
}
void delta(uint8_t *p,size_t n,int undo){
 if(undo){for(size_t i=1;i<n;i++)p[i]+=p[i-1];}
 else{for(size_t i=n-1;i;i--)p[i]-=p[i-1];}
}
void indices(uint8_t *p,size_t n,int undo){
 if(undo){for(size_t i=n/2;i--;){uint8_t a=p[i];p[2*i]=a&15;p[2*i+1]=a>>4;}}
 else{for(size_t i=0;i<n/2;i++)p[i]=p[2*i]|(p[2*i+1]<<4);}
}
