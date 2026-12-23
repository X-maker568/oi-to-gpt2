#pragma once
#include"console_io.h"
#include"tokenizer.h"
#include"inference.h"

struct token_score{
	int id;
	float score;
	bool operator<(const token_score&other)const{
		return score>other.score;//I want the biggest score first
	}
};
inline int sample(const vector<float>&score,bool greedy,mt19937&random_engine){
	int length=(int)score.size();
	if(greedy){//just take the id with the highest score
		int best=0;
		for(int i=1;i<length;i++){
			if(score[i]>score[best])best=i;
		}
		return best;
	}

	//only draw from the top 40
	const int k=40;
	const float temperature=0.8f;
	vector<token_score>candidate(length);
	for(int i=0;i<length;i++){
		candidate[i].id=i;
		candidate[i].score=score[i];
	}
	partial_sort(candidate.begin(),candidate.begin()+k,candidate.end());

	//lower temperature gives the top few tokens a better chance
	vector<float>top(k);
	for(int i=0;i<k;i++)top[i]=candidate[i].score/temperature;
	vector<float>probability=softmax(top);
	discrete_distribution<int>pick(probability.begin(),probability.end());
	int index=pick(random_engine);//0..39 here, I still need the vocab id
	return candidate[index].id;
}

//I keep the ids as well as the cache. The ids let me rebuild a shorter window.
struct TokenWindow{
	vector<int>ids;
	int start(const vector<int>&prompt){
		int skip=max(0,(int)prompt.size()-CONTEXT_LENGTH);
		ids.assign(prompt.begin()+skip,prompt.end());
		return skip;
	}
	bool append(int id){
		bool full=ids.size()==CONTEXT_LENGTH;
		if(full)ids.erase(ids.begin(),ids.begin()+CONTEXT_LENGTH/4);//drop 256, keep 768, then append
		ids.push_back(id);
		return full;
	}
};

struct Generation{
	GPT2 model;
	TokenWindow window;
	const Tokenizer&tokenizer;
	mt19937 random_engine;
	console_io::Stream output;
	bool ended=false;
	explicit Generation(const Tokenizer&t):tokenizer(t){
		random_engine.seed((unsigned)chrono::high_resolution_clock::now().time_since_epoch().count());
	}

	void start(const vector<int>&ids){
		model.reset();
		ended=false;
		output.pending.clear();
		int skip=window.start(ids);
		if(skip)cerr<<"Skipped the first "<<skip<<(skip==1?" token.":" tokens.")<<" Using the last "<<CONTEXT_LENGTH<<".\n";
	}

	bool read_prompt(const string&prompt,bool interactive){
		vector<int>ids;
		try{
			ids=tokenizer.encode(prompt);
		}catch(const range_error&){
			cerr<<"Could not read the prompt. Use UTF-8 text.\n";
			return false;
		}
		if(ids.empty()){
			cerr<<"The prompt is empty. Give me at least one token.\n";
			return false;
		}
		start(ids);
		if(interactive&&window.ids.size()>32){
			console_io::write("Reading "+to_string(window.ids.size())+" tokens...\n");
		}
		return true;
	}

	vector<float>scores(){
		//On the first call I need the whole prompt. After that I usually have one new id.
		while(model.size()<(int)window.ids.size())model.push(window.ids[model.size()]);
		return model.logits();
	}
	void feed(int id){
		if(window.append(id)){
			//The retained tokens now have different position embeddings.
			//Just moving the old K and V rows would give me the wrong answer.
			model.reset();
			cerr<<"\nContext full. Keeping "<<window.ids.size()-1<<" previous tokens plus the new one.\n";
		}
	}
	void extend(int n,bool greedy){
		for(int i=0;i<n;i++){
			int id=sample(scores(),greedy,random_engine);
			if(id==Tokenizer::EOS){
				ended=true;
				break;
			}
			output.append(tokenizer.decode(id));
			feed(id);//the next call to scores() will process it, even after /more
		}
		console_io::write("\n");
	}
};
