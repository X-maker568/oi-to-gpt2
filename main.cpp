#include"console_io.h"//include windows.h before using namespace std
#include"loader.h"
#include"test.h"
#include"generation.h"

//F11 on main.cpp only compiles this file. The project compiles all four.
#ifndef GPT2_SEPARATE_BUILD
#include"math_ops.cpp"
#include"loader.cpp"
#include"test.cpp"
#endif

using console_io::write;

int token_limit(const string&text){//number after /tokens or --tokens, 0 means invalid
	if(text.empty()||text.size()>4)return 0;
	int n=0;
	for(int i=0;i<(int)text.size();i++){
		if(text[i]<'0'||text[i]>'9')return 0;
		n=n*10+text[i]-'0';
	}
	if(n>CONTEXT_LENGTH)return 0;
	return n;
}

//Read a paragraph. I want the line breaks inside it, not the final one added by the editor.
bool read_text(const string&path,string&text){
	ifstream input(path,ios::binary);
	if(!input)return false;
	string line;
	text.clear();
	bool first=true;
	while(getline(input,line)){
		if(!line.empty()&&line.back()=='\r')line.pop_back();
		if(first&&line.substr(0,3)=="\xef\xbb\xbf")line.erase(0,3);
		if(!first)text+='\n';
		text+=line;
		first=false;
	}
	return !input.bad();
}
string find_file(const string&name,const string&folder,const string&model){
	if(ifstream(folder+name,ios::binary))return folder+name;
	if(ifstream(console_io::folder(model)+name,ios::binary))return console_io::folder(model)+name;
	return name;
}

bool austen(Generation&g,const string&path,bool full){
	string line;
	if(!read_text(path,line)){
		cerr<<"Cannot read "<<path<<". Keep examples/austen.txt with the project.\n";
		return false;
	}
	if(!g.read_prompt(line,false))return false;
	write("Jane Austen, Pride and Prejudice, chapter 1\n");
	if(full){
		//Hide the last word and the full stop. Keep the space at the start of each BPE piece.
		vector<int>ids=g.window.ids;
		int n=(int)ids.size()-2;
		if(n<=15||g.tokenizer.decode(ids.back())!="."){
			cerr<<"Expected the opening sentence in examples/austen.txt.\n";
			return false;
		}
		int word=ids[n],period=ids[n+1];
		string prefix;
		for(int i=0;i<n;i++)prefix+=g.tokenizer.decode(ids[i]);
		write("Fill in the blank\n"+prefix+" ____\n\n");
		string answer=g.tokenizer.decode(word);
		if(!answer.empty()&&answer[0]==' ')answer.erase(0,1);
		write("Tokens   First choice   Rank of '"+answer+"'   P('"+answer+"')\n");
		ostringstream table;
		table<<fixed<<setprecision(2);
		for(int k:{4,15,n}){//start at " in", at " a single man", then at the first word
			g.start(vector<int>(ids.begin()+n-k,ids.begin()+n));
			vector<float>score=g.scores();
			int best=sample(score,true,g.random_engine);
			int rank=1;
			for(float x:score)if(x>score[word])rank++;
			//All 50,257 tokens count here, even when the word isn't in the top 40.
			table<<setw(6)<<k<<"   "<<left<<setw(15)<<g.tokenizer.decode(best)
				 <<right<<setw(9)<<rank<<setw(14)<<100*softmax(score)[word]<<"%\n";
		}
		write(table.str());
		g.feed(word);
		vector<float>p=softmax(g.scores());
		int comma=g.tokenizer.encode(",")[0];
		ostringstream punctuation;
		punctuation<<fixed<<setprecision(2)<<"\nAfter "<<answer
			<<"   comma "<<100*p[comma]<<"%   full stop "<<100*p[period]<<"%\n";
		write(punctuation.str());

		//Run the same prefix again, this time letting the model pick every token.
		g.start(vector<int>(ids.begin(),ids.begin()+n));
		write("\nWithout the ending (29 greedy tokens)\nPrompt > "+prefix+"\nGPT-2  >");
		g.extend(29,true);
		g.start(ids);
		write("\n");
	}
	write("With Austen's full stop (20 greedy tokens)\nAusten > "+line+"\nGPT-2  >");
	g.extend(20,true);
	return true;
}

void interactive_mode(Generation&g,int tokens,bool greedy,const string&example){
	austen(g,example,false);
	write("\nType a prompt and press Enter. A new prompt starts over.\n");
	write("/demo  Try the missing word     /paste  Enter a passage, then /end\n");
	write("/more  Keep writing             /tokens 256  Change the length\n");
	write("/greedy    /sample    /exit\n");
	write(string(greedy?"Greedy":"Sampling")+" mode, up to "+to_string(tokens)+" new tokens per turn.\n");

	string prompt;
	while(true){
		write("\nPrompt > ");
		if(!console_io::read_line(prompt))break;
		if(prompt=="/exit"||prompt=="/quit")break;
		if(prompt.empty())continue;
		if(prompt=="/demo"){
			austen(g,example,true);
			continue;
		}
		if(prompt=="/greedy"){
			greedy=true;
			write("Greedy mode. Pick the highest score each time.\n");
			continue;
		}
		if(prompt=="/sample"){
			greedy=false;
			write("Sampling from the top 40 tokens at temperature 0.8.\n");
			continue;
		}
		if(prompt=="/tokens"||prompt.substr(0,8)=="/tokens "){
			int n=prompt.size()>8?token_limit(prompt.substr(8)):0;
			if(n>0)tokens=n;
			write("Up to "+to_string(tokens)+" new tokens. Use /tokens 1 to /tokens 1024.\n");
			continue;
		}
		if(prompt=="/more"){
			if(g.window.ids.empty()||g.ended){
				write("Start a new prompt first.\n");
				continue;
			}
			write("GPT-2  >");
		}else{
			if(prompt=="/paste"){
				write("Paste your text. Type /end on a line by itself.\n");
				string line;
				prompt.clear();
				bool first=true;
				while(console_io::read_line(line)&&line!="/end"){
					if(!first)prompt+='\n';
					prompt+=line;
					first=false;
				}
			}
			if(!g.read_prompt(prompt,true))continue;
			write("GPT-2  > ");
			g.output.append(prompt);
		}
		g.extend(tokens,greedy);
		if(g.ended)write("(End of text)\n");
	}
}

int main(int argc,char*argv[]){
	check(sizeof(void*)==8,"use a 64-bit compiler (MinGW-w64 in Red Panda C++)");
	//F11 starts with no arguments
	string program=argv[0];
	program.erase(0,console_io::folder(program).size());
	const string usage="Usage: "+program+" [model.safetensors] [--prompt TEXT | --prompt-file FILE] [--tokens N] [--greedy]\n"
		"  --tokens N     Set the number of new tokens per turn (1..1024, default 128).\n"
		"  --prompt-file  Read a UTF-8 passage. Without a prompt, start interactive mode.\n"
		"  --demo         Try the opening of Pride and Prejudice with three context lengths.\n"
		"  --self-test    Check the math, tokenizer and context window without weights.\n"
		"  --check        Check the math and print the model tensors and sample weights.";
	string folder=console_io::program_dir(argv[0]),path,prompt;
	bool once=false,greedy=false,diagnostics=false,self_test=false,demo=false;
	int tokens=128;
	for(int i=1;i<argc;i++){
		string arg=argv[i];
		if((arg=="--prompt"||arg=="--prompt-file")&&i+1<argc){
			check(!once,"use just one of --prompt and --prompt-file");
			once=true;
			i++;
			if(arg=="--prompt")prompt=console_io::argument_text(i,argv);
			else check(read_text(argv[i],prompt),"cannot read prompt file "+string(argv[i]));
		}else if(arg=="--tokens"&&i+1<argc){
			i++;
			tokens=token_limit(argv[i]);
			check(tokens>0,"expected --tokens 1..1024");
		}else if(arg=="--greedy")greedy=true;
		else if(arg=="--demo")demo=true;
		else if(arg=="--check")diagnostics=true;
		else if(arg=="--self-test")self_test=true;
		else if(arg=="--help"){
			cout<<usage<<endl;
			return 0;
		}else if(arg.substr(0,2)!="--"&&path.empty())path=arg;
		else{
			cerr<<usage<<endl;
			return 1;
		}
	}

	if(diagnostics)check(argc==(path.empty()?2:3),"use --check with just the optional model path");
	if(demo)check(argc==(path.empty()?2:3),"use --demo with just the optional model path");
	if(self_test){
		check(argc==2,"use --self-test on its own");
		test_basic_operations();
		test_tokenizer(find_file("vocab.bpe",folder,""));
		test_window();
		cout<<"Math, tokenizer and context window tests passed."<<endl;
		return 0;
	}
	if(path.empty())path=find_file("model.safetensors",folder,"");
	if(diagnostics)test_basic_operations();
	else if(!once&&!demo)write("GPT-2 124M   |   Loading weights...\n");
	read_header(path);
	if(diagnostics)print_header();
	load_weights();
	check_all_tensors_used(diagnostics);
	print_parameter_count(diagnostics);
	if(diagnostics){
		print_samples();
		return 0;
	}

	Tokenizer tokenizer(find_file("vocab.bpe",folder,path));
	Generation g(tokenizer);
	if(once){
		if(!g.read_prompt(prompt,false))return 1;
		g.extend(tokens,greedy);
		return 0;
	}
	string example=find_file("examples/austen.txt",folder,path);
	if(demo)return austen(g,example,true)?0:1;
	interactive_mode(g,tokens,greedy,example);
	return 0;
}
