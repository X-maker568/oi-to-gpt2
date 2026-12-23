#pragma once
#include"config.h"

namespace utf8{
//Number of bytes in one character. A token can end halfway through it.
//0 means wait for more bytes, -1 means this sequence can't be UTF-8.
inline int read(const string&text,size_t i,char32_t&c){
	unsigned char first=text[i];
	if(first<128){
		c=first;
		return 1;
	}
	if(first<0xc2||first>0xf4)return -1;
	int n=first<0xe0?2:(first<0xf0?3:4);
	c=first&(0x7f>>n);
	for(int j=1;j<n;j++){
		if(i+j>=text.size())return 0;
		unsigned char byte=text[i+j];
		if((byte&0xc0)!=0x80)return -1;//each continuation byte starts with 10 in binary
		c=(c<<6)|(byte&63);
	}
	//Reject overlong encodings, surrogates and values past U+10FFFF.
	if((n==3&&c<0x800)||(n==4&&c<0x10000))return -1;
	if((c>=0xd800&&c<=0xdfff)||c>0x10ffff)return -1;
	return n;
}
}
