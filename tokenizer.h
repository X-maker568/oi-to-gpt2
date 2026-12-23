#pragma once
#include"tensor.h"
#include"unicode_categories.h"
#include"utf8.h"

struct Tokenizer{
private:
	int byte_id[256];//byte -> token id
	vector<string>pieces;//pieces[i] holds the raw bytes for token i
	map<pair<int,int>,int>merges;//merges[{a,b}] is the new id after merging a and b

	void load_bytes(map<string,int>&symbol){
		//number the printable bytes first. Give the rest symbols starting at U+0100.
		vector<int>order,other;
		for(int i=0;i<256;i++){
			if((33<=i&&i<=126)||(161<=i&&i<=172)||i>=174)order.push_back(i);
			else other.push_back(i);
		}
		int direct_count=(int)order.size();
		for(int i=0;i<(int)other.size();i++)order.push_back(other[i]);

		for(int id=0;id<256;id++){
			int b=order[id];
			int code=b;
			if(id>=direct_count)code=256+id-direct_count;
			//The alphabet only goes up to U+0143, so two bytes are enough.
			string name;
			if(code<128)name+=(char)code;
			else{
				name+=(char)(0xc0|(code>>6));
				name+=(char)(0x80|(code&63));
			}
			byte_id[b]=id;
			symbol[name]=id;
			pieces.push_back(string(1,(char)b));
		}
	}
	void load_merges(ifstream&file,map<string,int>&symbol){
		string line,left,right;
		getline(file,line);
		check(line=="#version: 0.2","unknown BPE file version");
		//one pair per line. New ids start at 256, smaller ids merge first.
		while(file>>left>>right){
			check(symbol.count(left)&&symbol.count(right),"invalid BPE pair");
			int a=symbol[left],b=symbol[right];
			int id=(int)pieces.size();
			check(id<EOS&&!symbol.count(left+right),"duplicate or extra BPE rule");
			merges[{a,b}]=id;
			symbol[left+right]=id;
			pieces.push_back(pieces[a]+pieces[b]);
		}
	}
	int next_piece(const u32string&text,int start)const{//return the start of the next piece
		int length=(int)text.size();
		//"I'm" -> "I" + "'m"
		if(text[start]==U'\''){
			static const u32string suffix[]={U"'s",U"'t",U"'re",U"'ve",U"'m",U"'ll",U"'d"};
			for(int i=0;i<7;i++){
				int n=(int)suffix[i].size();
				if(text.substr(start,n)==suffix[i])return start+n;
			}
		}
		//In the Austen example, " wife" is one token (3656). Keep the space.
		int i=start;
		if(text[i]==U' '&&i+1<length&&gpt2_category(text[i+1])!='S')i++;
		char type=gpt2_category(text[i]);
		while(i<length&&gpt2_category(text[i])==type)i++;
		//if more text follows, leave the last space for the next piece
		if(type=='S'&&i<length&&i>start+1)i--;
		return i;
	}
	void encode_piece(const string&bytes,vector<int>&tokens)const{
		//1. start with one token per byte
		vector<int>part;
		for(int i=0;i<(int)bytes.size();i++){
			int b=(unsigned char)bytes[i];
			part.push_back(byte_id[b]);
		}
		while(part.size()>1){
			//2. find the adjacent pair with the smallest merge id
			int best=VOCABULARY_SIZE;
			pair<int,int>chosen;
			int length=(int)part.size();
			for(int i=0;i+1<length;i++){
				pair<int,int>current={part[i],part[i+1]};
				auto it=merges.find(current);
				if(it!=merges.end()&&it->second<best){
					best=it->second;
					chosen=current;
				}
			}
			if(best==VOCABULARY_SIZE)break;
			//3. merge this pair from left to right. Skip both ids after each match.
			vector<int>result;
			int i=0;
			while(i<length){
				if(i+1<length&&part[i]==chosen.first&&part[i+1]==chosen.second){
					result.push_back(best);
					i+=2;
				}else{
					result.push_back(part[i]);
					i++;
				}
			}
			part.swap(result);
		}
		for(int i=0;i<(int)part.size();i++)tokens.push_back(part[i]);
	}
public:
	static const int EOS=VOCABULARY_SIZE-1;//50256 means end of text
	explicit Tokenizer(const string&path){
		ifstream file(path);
		check(file.is_open(),"cannot open "+path+". Keep vocab.bpe in the working directory or beside the executable or model.");
		map<string,int>symbol;//symbol in vocab.bpe -> token id
		load_bytes(symbol);
		load_merges(file,symbol);
		check(pieces.size()==EOS,"incomplete GPT-2 vocabulary");
		check(encode("Hello, world!")==vector<int>{15496,11,995,0},"wrong GPT-2 vocabulary");
	}
	vector<int>encode(const string&text)const{//text -> token ids
		//split by character type first, then run BPE on the UTF-8 bytes of each piece
		u32string characters;
		vector<size_t>offset;//BPE needs the original bytes for each piece
		for(size_t i=0;i<text.size();){
			char32_t c;
			int n=utf8::read(text,i,c);
			if(n<=0)throw range_error("Invalid UTF-8");
			characters+=c;
			offset.push_back(i);
			i+=n;
		}
		offset.push_back(text.size());
		vector<int>tokens;
		int start=0;
		while(start<(int)characters.size()){
			int end=next_piece(characters,start);
			string bytes=text.substr(offset[start],offset[end]-offset[start]);
			encode_piece(bytes,tokens);
			start=end;
		}
		return tokens;
	}
	const string&decode(int id)const{//one token id -> its bytes
		return pieces.at(id);
	}
};
