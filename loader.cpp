#include"loader.h"
#include"third_party/json.hpp"
//these are the weights declared with extern in weights.h
Matrix token_embedding;
Matrix position_embedding;
block_weights layers[NUMBER_OF_LAYERS];
layer_normalization_weights final_ln;

struct tensor_information{
	string name,data_type;
	vector<long long>shape;
	long long begin,end;
	bool operator<(const tensor_information& other)const{
		return begin==other.begin?end<other.end:begin<other.begin;
	}
};
ifstream model_file;
long long file_size,header_length,parameter_count;
map<string,tensor_information>tensors;
set<string>loaded,skipped;

static vector<tensor_information>tensors_by_offset(){//sort by where each tensor starts in the file
	vector<tensor_information>result;
	for(const auto&item:tensors)result.push_back(item.second);
	sort(result.begin(),result.end());
	return result;
}

void read_header(string path){
	model_file.open(path,ios::binary);
	check(model_file.is_open(),"cannot open "+path+". Run python tools/get_model.py or pass the checkpoint path.");
	model_file.seekg(0,ios::end);
	file_size=model_file.tellg();
	model_file.seekg(0,ios::beg);
	check(file_size>=8,"file is shorter than 8 bytes");
	unsigned char bytes[8];
	model_file.read((char*)bytes,8);
	check(model_file.gcount()==8,"cannot read header length");
	unsigned long long length=0;
	for(int i=7;i>=0;i--)length=length*256+bytes[i];//little-endian, bytes[0] is the low byte
	check(length>0&&length<=(unsigned long long)(file_size-8),"bad header length");
	header_length=length;
	const long long data_size=file_size-8-header_length;
	string text(header_length,' ');
	model_file.read(&text[0],header_length);
	check(model_file.gcount()==header_length,"cannot read header");
	nlohmann::json header=nlohmann::json::parse(text,nullptr,false);
	check(!header.is_discarded()&&header.is_object(),"header is not a json object");
	for(auto item:header.items()){
		if(item.key()=="__metadata__")continue;
		nlohmann::json value=item.value();
		check(value.is_object()&&value.contains("dtype")&&value["dtype"].is_string(),"bad dtype: "+item.key());
		check(value.contains("shape")&&value["shape"].is_array(),"bad shape: "+item.key());
		check(value.contains("data_offsets")&&value["data_offsets"].is_array()&&value["data_offsets"].size()==2,"bad data_offsets: "+item.key());
		check(value["data_offsets"][0].is_number_integer()&&value["data_offsets"][1].is_number_integer(),"bad data_offsets: "+item.key());
		tensor_information tensor;
		tensor.name=item.key();
		tensor.data_type=value["dtype"].get<string>();
		for(auto dimension:value["shape"]){
			check(dimension.is_number_integer()&&dimension.get<long long>()>=0,"bad shape: "+item.key());
			tensor.shape.push_back(dimension.get<long long>());
		}
		tensor.begin=value["data_offsets"][0].get<long long>();
		tensor.end=value["data_offsets"][1].get<long long>();
		check(0<=tensor.begin&&tensor.begin<=tensor.end&&tensor.end<=data_size,"data_offsets out of file: "+tensor.name);
		tensors[tensor.name]=tensor;
	}
	//each tensor starts where the last one ends, even the masks I skip later
	long long next_offset=0;
	for(const auto&tensor:tensors_by_offset()){
		check(tensor.begin>=next_offset,"overlapping tensor data: "+tensor.name);
		check(tensor.begin==next_offset,"gap before tensor: "+tensor.name);
		next_offset=tensor.end;
	}
	check(next_offset==data_size,"unexpected trailing data");
}
void print_header(){
	const auto sorted_tensors=tensors_by_offset();
	cout<<"file size: "<<file_size<<" bytes, header length: "<<header_length<<" bytes, "<<sorted_tensors.size()<<" tensors"<<endl;
	for(int i=0;i<(int)sorted_tensors.size();i++){
		size_t dimensions=sorted_tensors[i].shape.size();
		cout<<left<<setw(28)<<sorted_tensors[i].name<<setw(6)<<sorted_tensors[i].data_type<<'[';
		for(size_t j=0;j<dimensions;j++)cout<<sorted_tensors[i].shape[j]<<(j+1==dimensions?"":", ");
		cout<<']'<<endl;
	}
	cout<<right;
}
//check the type, shape and byte count before reading
vector<float>read_tensor(string name,vector<long long>shape){
	check(tensors.count(name),"missing tensor: "+name);
	check(!loaded.count(name),"tensor loaded twice: "+name);
	tensor_information tensor=tensors[name];
	check(tensor.data_type=="F32","dtype is not F32: "+name);
	check(tensor.shape==shape,"shape mismatch: "+name);
	long long count=1;
	for(int i=0;i<(int)shape.size();i++)count*=shape[i];
	check(tensor.end-tensor.begin==count*4,"byte count mismatch: "+name);
	vector<float>result(count);
	model_file.seekg(8+header_length+tensor.begin);//8 bytes for the length, then the JSON header, then the tensor data
	//safetensors and x86 are both little-endian, so I can read straight into floats
	model_file.read((char*)result.data(),count*4);
	check(model_file.gcount()==count*4,"cannot read: "+name);
	long long not_finite=0;
	for(long long i=0;i<count;i++)not_finite+=!isfinite(result[i]);
	check(not_finite==0,"NaN or Inf in "+name);
	loaded.insert(name);
	parameter_count+=count;
	return result;
}
Matrix read_matrix(string name,int rows,int columns){
	Matrix result;
	result.rows=rows;
	result.columns=columns;
	result.data=read_tensor(name,{rows,columns});
	return result;
}
vector<float>read_vector(string name,int length){
	return read_tensor(name,{length});
}
void load_weights(){
	token_embedding=read_matrix("wte.weight",VOCABULARY_SIZE,DIMENSION);
	position_embedding=read_matrix("wpe.weight",CONTEXT_LENGTH,DIMENSION);
	for(int i=0;i<NUMBER_OF_LAYERS;i++){
		string prefix="h."+to_string(i)+".";
		layers[i].ln1.gamma=read_vector(prefix+"ln_1.weight",DIMENSION);
		layers[i].ln1.beta=read_vector(prefix+"ln_1.bias",DIMENSION);
		//Conv1D already stores W as [in, out]. Use XW + b as is.
		layers[i].attention.W_QKV=read_matrix(prefix+"attn.c_attn.weight",DIMENSION,3*DIMENSION);
		layers[i].attention.b_QKV=read_vector(prefix+"attn.c_attn.bias",3*DIMENSION);
		layers[i].attention.W_O=read_matrix(prefix+"attn.c_proj.weight",DIMENSION,DIMENSION);
		layers[i].attention.b_O=read_vector(prefix+"attn.c_proj.bias",DIMENSION);
		layers[i].ln2.gamma=read_vector(prefix+"ln_2.weight",DIMENSION);
		layers[i].ln2.beta=read_vector(prefix+"ln_2.bias",DIMENSION);
		layers[i].mlp.W1=read_matrix(prefix+"mlp.c_fc.weight",DIMENSION,MLP_DIMENSION);
		layers[i].mlp.b1=read_vector(prefix+"mlp.c_fc.bias",MLP_DIMENSION);
		layers[i].mlp.W2=read_matrix(prefix+"mlp.c_proj.weight",MLP_DIMENSION,DIMENSION);
		layers[i].mlp.b2=read_vector(prefix+"mlp.c_proj.bias",DIMENSION);
		skipped.insert(prefix+"attn.bias");//attention mask, no weights to load
		skipped.insert(prefix+"attn.masked_bias");
	}
	final_ln.gamma=read_vector("ln_f.weight",DIMENSION);
	final_ln.beta=read_vector("ln_f.bias",DIMENSION);
	skipped.insert("lm_head.weight");//the output layer uses token_embedding too
}
void check_all_tensors_used(bool verbose){
	for(auto item:tensors){
		if(skipped.count(item.first)){
			if(verbose)cout<<"skipped: "<<item.first<<endl;
			continue;
		}
		check(loaded.count(item.first),"unexpected tensor in header: "+item.first);
	}
}
long long block_parameter_count(int i){
	return layers[i].ln1.gamma.size()+layers[i].ln1.beta.size()
		+layers[i].attention.W_QKV.data.size()+layers[i].attention.b_QKV.size()
		+layers[i].attention.W_O.data.size()+layers[i].attention.b_O.size()
		+layers[i].ln2.gamma.size()+layers[i].ln2.beta.size()
		+layers[i].mlp.W1.data.size()+layers[i].mlp.b1.size()
		+layers[i].mlp.W2.data.size()+layers[i].mlp.b2.size();
}
void print_parameter_count(bool verbose){
	long long blocks=0;
	for(int i=0;i<NUMBER_OF_LAYERS;i++)blocks+=block_parameter_count(i);
	long long total=token_embedding.data.size()+position_embedding.data.size()+blocks+final_ln.gamma.size()+final_ln.beta.size();
	check(total==parameter_count,"parameter count does not match the loaded tensors");
	check(total==EXPECTED_PARAMETER_COUNT,"parameter count is not 124439808");
	if(!verbose)return;
	cout<<left;
	cout<<setw(24)<<"token_embedding"<<token_embedding.data.size()<<endl;
	cout<<setw(24)<<"position_embedding"<<position_embedding.data.size()<<endl;
	cout<<setw(24)<<"one block"<<block_parameter_count(0)<<endl;
	cout<<setw(24)<<"12 blocks"<<blocks<<endl;
	cout<<setw(24)<<"final_ln"<<final_ln.gamma.size()+final_ln.beta.size()<<endl;
	cout<<setw(24)<<"total"<<total<<endl;
	cout<<right;
	cout<<total<<" parameters loaded."<<endl;
}
void print_samples(){//compare these numbers with tools/check_weights.py
	cout<<fixed<<setprecision(6);
	cout<<"wte.weight[0][0..3]:          ";
	for(int j=0;j<4;j++)cout<<token_embedding(0,j)<<(j==3?'\n':' ');
	cout<<"wte.weight[50256][764..767]:  ";
	for(int j=764;j<768;j++)cout<<token_embedding(50256,j)<<(j==767?'\n':' ');
	cout<<"h.11.attn.c_attn.weight[767][2300..2303]: ";
	for(int j=2300;j<2304;j++)cout<<layers[11].attention.W_QKV(767,j)<<(j==2303?'\n':' ');
	cout<<"ln_f.bias[0..3]:              ";
	for(int j=0;j<4;j++)cout<<final_ln.beta[j]<<(j==3?'\n':' ');
	cout.unsetf(ios::fixed);
}
