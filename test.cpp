#include"generation.h"
#include"test.h"
void test_basic_operations(){
	Matrix A(2,2),B(2,2);
	A(0,0)=1,A(0,1)=2,A(1,0)=3,A(1,1)=4;
	B(0,0)=5,B(0,1)=6,B(1,0)=7,B(1,1)=8;
	Matrix C=matrix_multiply(A,B);
	Matrix Y=linear(A,B,{1,-1});
	vector<float>probability=softmax({1,2,3}),large=softmax({1000,1001,1002});
	check(C(0,0)==19&&C(0,1)==22&&C(1,0)==43&&C(1,1)==50,"matrix_multiply test failed");
	check(Y(0,0)==20&&Y(0,1)==21&&Y(1,0)==44&&Y(1,1)==49,"linear test failed");
	const float tolerance=1e-6f;
	check(gelu(0)==0&&abs(gelu(1)-0.841192f)<tolerance,"gelu test failed");
	const float expected[]={0.09003057f,0.24472847f,0.66524096f};
	check(probability.size()==3&&large.size()==3,"softmax: wrong size");
	for(int i=0;i<3;i++){
		check(abs(probability[i]-expected[i])<tolerance,"softmax test failed");
		check(abs(large[i]-expected[i])<tolerance,"softmax: large inputs failed");
	}
	const float mask=-numeric_limits<float>::infinity();
	check(softmax({-2e9f,-2e9f})==vector<float>{0.5f,0.5f},"softmax: negative inputs failed");
	check(softmax({mask,0})==vector<float>{0,1},"softmax: masked input failed");
	check(softmax({mask,mask})==vector<float>{0,0},"softmax: fully masked row failed");
	cout<<fixed<<setprecision(4);
	cout<<"matrix_multiply: "<<C(0,0)<<' '<<C(0,1)<<' '<<C(1,0)<<' '<<C(1,1)<<"   expected 19 22 43 50"<<endl;
	cout<<"linear:          "<<Y(0,0)<<' '<<Y(0,1)<<' '<<Y(1,0)<<' '<<Y(1,1)<<"   expected 20 21 44 49"<<endl;
	cout<<"gelu(0) = "<<gelu(0)<<", gelu(1) = "<<gelu(1)<<"   expected 0.0000, 0.8412"<<endl;
	cout<<"softmax([1,2,3])          = "<<probability[0]<<' '<<probability[1]<<' '<<probability[2]<<"   expected 0.0900 0.2447 0.6652"<<endl;
	cout<<"softmax([1000,1001,1002]) = "<<large[0]<<' '<<large[1]<<' '<<large[2]<<"   expected the same"<<endl;
	cout<<"sum = "<<probability[0]+probability[1]+probability[2]<<endl;
	cout.unsetf(ios::fixed);
	cout<<setprecision(6);
}

void test_tokenizer(const string&path){
	Tokenizer tokenizer(path);
	vector<int>ids=tokenizer.encode("Hello, world!");
	check(ids==vector<int>{15496,11,995,0},"unexpected ids for Hello, world!");
	cout<<"Hello, world! ->";
	for(int id:ids)cout<<' '<<id;
	cout<<endl;
	check(tokenizer.encode("I want to change the world")==vector<int>{40,765,284,1487,262,995},
		"wrong token ids for the notebook example");
	check(tokenizer.decode(835)==" way","wrong first token in the five-token example");
	//a space before a word changes its id
	check(tokenizer.encode("Hello")==vector<int>{15496},"wrong id for Hello");
	check(tokenizer.encode(" Hello")==vector<int>{18435},"wrong id for a space followed by Hello");
	for(const string&text:vector<string>{"I'm here.\n\n", "a  b \t", "caf\xc3\xa9", "\xe4\xb8\xad\xe6\x96\x87","a\xf0\x9f\x98\x80!"}){
		string decoded;
		for(int id:tokenizer.encode(text))decoded+=tokenizer.decode(id);
		check(text==decoded,"tokenizer round trip failed");
	}
	//A token can end in the middle of a character, a complete prompt can't.
	for(const string&bad:vector<string>{"\xc2","\xe0\x80\x80","\xed\xa0\x80","\xf4\x90\x80\x80","\xf0\x9f!"}){
		bool rejected=false;
		try{
			tokenizer.encode(bad);
		}catch(const range_error&){
			rejected=true;
		}
		check(rejected,"tokenizer accepted invalid UTF-8");
	}
}

void test_window(){
	TokenWindow w;
	vector<int>ids(CONTEXT_LENGTH+1);
	iota(ids.begin(),ids.end(),0);//skip 0, then drop 1..256 when the next token arrives
	check(w.start(ids)==1&&w.ids.front()==1&&w.ids.back()==1024,"wrong prompt suffix");
	check(w.append(1025),"expected a full window");
	check(w.ids.size()==769&&w.ids.front()==257&&w.ids.back()==1025,"wrong window after shifting");
	for(int i=0;i<769;i++)check(w.ids[i]==i+257,"token order changed");
	check(w.start({42})==0&&w.ids.size()==1,"window was not reset");
	check(!w.append(43)&&w.ids==vector<int>{42,43},"lost a token");
}
