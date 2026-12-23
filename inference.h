#pragma once
#include"weights.h"
#include"math_ops.h"

//one token at a time, so X is 1 x 768
inline Matrix layer_norm(const Matrix&X,const layer_normalization_weights&W){
	double mean=0,variance=0;
	for(int j=0;j<DIMENSION;j++)mean+=X(0,j);
	mean/=DIMENSION;
	for(int j=0;j<DIMENSION;j++){
		double difference=X(0,j)-mean;
		variance+=difference*difference;
	}
	variance/=DIMENSION;
	double scale=1.0/sqrt(variance+EPSILON);

	Matrix Y(1,DIMENSION);
	for(int j=0;j<DIMENSION;j++){
		double normalized=(X(0,j)-mean)*scale;
		Y(0,j)=(float)(normalized*W.gamma[j]+W.beta[j]);
	}
	return Y;
}
inline float dot_product(const Matrix&X,const Matrix&W,int row,int start,int length){
	//dot X[0] with W[row] from start to start+length-1
	//64 columns for one head, 768 for all 12. Keep the 4 sums in the same order.
	float sum0=0,sum1=0,sum2=0,sum3=0;
	for(int j=start;j<start+length;j+=4){
		sum0+=X(0,j)*W(row,j);
		sum1+=X(0,j+1)*W(row,j+1);
		sum2+=X(0,j+2)*W(row,j+2);
		sum3+=X(0,j+3)*W(row,j+3);
	}
	return (sum0+sum1)+(sum2+sum3);
}
struct attention_cache{//one cache per layer. Row t holds K and V for token t.
	Matrix K,V;
	attention_cache(){
		K=Matrix(CONTEXT_LENGTH,DIMENSION);
		V=Matrix(CONTEXT_LENGTH,DIMENSION);
	}
};
inline Matrix attention(const Matrix&X,const attention_weights&W,attention_cache&cache,int position){
	static_assert(NUMBER_OF_HEADS*HEAD_DIMENSION==DIMENSION,"wrong head size");
	static_assert(HEAD_DIMENSION%4==0,"dot requires multiples of four");

	Matrix QKV=linear(X,W.W_QKV,W.b_QKV);
	for(int j=0;j<DIMENSION;j++){
		cache.K(position,j)=QKV(0,DIMENSION+j);
		cache.V(position,j)=QKV(0,2*DIMENSION+j);
	}
	Matrix Y(1,DIMENSION);
	vector<float>score(position+1);//keys 0..position only, so there is no future score to mask
	float scale=1.0f/sqrt((float)HEAD_DIMENSION);
	for(int h=0;h<NUMBER_OF_HEADS;h++){
		int start=h*HEAD_DIMENSION;

		for(int t=0;t<=position;t++){
			score[t]=dot_product(QKV,cache.K,t,start,HEAD_DIMENSION)*scale;
		}
		vector<float>probability=softmax(score);

		for(int t=0;t<=position;t++){
			for(int j=start;j<start+HEAD_DIMENSION;j++){
				Y(0,j)+=probability[t]*cache.V(t,j);
			}
		}
	}
	return linear(Y,W.W_O,W.b_O);
}
inline Matrix mlp(const Matrix&X,const mlp_weights&W){//768 -> 3072 -> 768
	Matrix Y=linear(X,W.W1,W.b1);
	for(int j=0;j<MLP_DIMENSION;j++)Y(0,j)=gelu(Y(0,j));
	return linear(Y,W.W2,W.b2);
}
struct GPT2{
private:
	attention_cache cache[NUMBER_OF_LAYERS];
	Matrix hidden;//last token after all 12 layers and the final layer norm
	int position;
public:
	GPT2(){position=0;}
	void reset(){position=0;}//start at row 0 again. Attention only reads rows 0..position.
	void push(int token){//get the hidden state for this token
		check(token>=0&&token<VOCABULARY_SIZE,"invalid token id");
		check(position<CONTEXT_LENGTH,"context is full");

		//1. token embedding + position embedding
		Matrix X(1,DIMENSION);
		for(int j=0;j<DIMENSION;j++){
			X(0,j)=token_embedding(token,j)+position_embedding(position,j);
		}
		//2. add attention back to X, then do the same for the MLP
		for(int i=0;i<NUMBER_OF_LAYERS;i++){
			const block_weights&W=layers[i];
			Matrix normalized=layer_norm(X,W.ln1);
			Matrix attention_result=attention(normalized,W.attention,cache[i],position);
			for(int j=0;j<DIMENSION;j++)X(0,j)+=attention_result(0,j);

			normalized=layer_norm(X,W.ln2);
			Matrix mlp_result=mlp(normalized,W.mlp);
			for(int j=0;j<DIMENSION;j++)X(0,j)+=mlp_result(0,j);
		}
		//3. one last layer norm before predicting the next token
		hidden=layer_norm(X,final_ln);
		position++;
	}
	int size()const{return position;}
	vector<float>logits()const{//reuse the embedding table. One row gives one score.
		check(position>0,"empty prefix");
		vector<float>score(VOCABULARY_SIZE);
		for(int i=0;i<VOCABULARY_SIZE;i++){
			score[i]=dot_product(hidden,token_embedding,i,0,DIMENSION);
		}
		return score;
	}
};
