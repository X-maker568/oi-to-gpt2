#pragma once
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include<windows.h>
#include<shellapi.h>
#endif
#include"config.h"
#include"utf8.h"

//Windows console uses wide chars, GPT-2 uses UTF-8
namespace console_io{
inline string folder(const string&path){//keep the last slash so I can append the file name
	size_t i=path.find_last_of("/\\");
	if(i==string::npos)return "";
	return path.substr(0,i+1);
}
inline string program_dir(string program){//find the exe's folder even when I use a shortcut
#ifdef _WIN32
	char path[MAX_PATH];
	DWORD length=GetModuleFileNameA(NULL,path,MAX_PATH);
	if(length>0&&length<MAX_PATH)program.assign(path,length);
#endif
	return folder(program);
}
#ifdef _WIN32
inline string from_windows(const wstring&text){
	if(text.empty())return "";
	int length=(int)text.size();
	int n=WideCharToMultiByte(CP_UTF8,0,text.data(),length,NULL,0,NULL,NULL);
	if(n<=0)return "";
	string result(n,' ');
	WideCharToMultiByte(CP_UTF8,0,text.data(),length,&result[0],n,NULL,NULL);
	return result;
}
#endif
inline string argument_text(int index,char*argv[]){//read --prompt before Windows drops any non-ASCII chars
#ifdef _WIN32
	int count=0;
	LPWSTR*arguments=CommandLineToArgvW(GetCommandLineW(),&count);
	if(arguments){
		wstring text;
		if(index<count)text=arguments[index];
		LocalFree(arguments);
		return from_windows(text);
	}
#endif
	return argv[index];
}
inline void write(const string&text){
	if(text.empty())return;
#ifdef _WIN32
	HANDLE output=GetStdHandle(STD_OUTPUT_HANDLE);
	DWORD mode,written;
	if(GetConsoleMode(output,&mode)){
		//first call gets the size, second call does the conversion
		int length=(int)text.size();
		int count=MultiByteToWideChar(CP_UTF8,0,text.data(),length,NULL,0);
		if(count<=0)return;
		wstring result(count,L' ');
		MultiByteToWideChar(CP_UTF8,0,text.data(),length,&result[0],count);
		WriteConsoleW(output,result.data(),(DWORD)count,&written,NULL);
		return;
	}
#endif
	cout<<text<<flush;//keep UTF-8 when writing to a file or pipe
}
inline bool read_line(string&line){
#ifdef _WIN32
	HANDLE input=GetStdHandle(STD_INPUT_HANDLE);
	DWORD mode,count;
	if(GetConsoleMode(input,&mode)){
		wstring text;
		wchar_t buffer[1024];
		do{
			if(!ReadConsoleW(input,buffer,1024,&count,NULL)||count==0)return false;
			text.append(buffer,count);
		}while(text.back()!=L'\n');
		if(text[0]==26)return false;//Ctrl+Z
		text.pop_back();//drop the newline
		if(!text.empty()&&text.back()==L'\r')text.pop_back();
		line=from_windows(text);
		return true;
	}
#endif
	return (bool)getline(cin,line);
}

struct Stream{//one UTF-8 character can take several tokens. Wait for all its bytes.
	string pending;//save an incomplete character across calls, including /more
	void append(const string&bytes){
		pending+=bytes;
		string result;
		size_t i=0;
		while(i<pending.size()){
			char32_t c;
			int n=utf8::read(pending,i,c);
			if(n==0)break;//wait for the next token
			if(n<0){
				i++;
				continue;
			}
			if((c>=32&&c!=127)||c=='\n'||c=='\t')result.append(pending,i,n);
			i+=n;
		}
		pending.erase(0,i);
		write(result);
	}
};
}
