// This code has been adapted from the original code of the jstream paper from SC'20
// https://inria.hal.science/hal-03117491/file/main.pdf

#ifndef MODEL_CC
#define MODEL_CC

#include <cstdio>

#include "model.h"
#include "common.h"
//#define LOGC(X) ceil(log2(X))
/*
#define LOGC(X) logc(X)
#define REVERSE_LOGC(X) pow(2,X)
#define AVERAGE_BIN(X) X*3/4
*/

#define FACTOR 1
#define LOGC(X) X/FACTOR
#define REVERSE_LOGC(X) X*FACTOR
#define AVERAGE_BIN(X) (2*X)/2

uint64_t ** intervalsp = new uint64_t*[1];
uint64_t ** notsmallerp = new uint64_t*[1];
uint64_t ** notsmallerweightedp = new uint64_t*[1];


unsigned int logc(unsigned int n)
{
	if (n == 0)
	return 0;

	unsigned int msb = 0;
	while (n != 0)
	{
		n = n >> 1;
		msb++;
	}

	return (msb);
}

// gold_temp_v is the input matrix in coordinate format, sorted column-major
// (by col, then row), with exactly ne entries and no sentinel after them.
// Builds the histogram of gaps between consecutive non-zeros of each column
// (intervals[d], counting the gaps before the first and after the last) and
// its suffix sums: notsmaller[d] = number of gaps of length >= d,
// notsmallerweighted[d] = their total length. active_cols() reads these.
//
// A gap length d lies in [0, nr] (d = nr for an empty column) and
// active_cols() reads index Ti <= nc, so the arrays hold max(nr, nc) + 1
// entries and are zeroed and suffix-summed over all of them. The original
// assumed nr == nc and a sentinel at gold_temp_v[ne]: it read one entry past
// the input, left intervals[nc+1 .. nr] uninitialised when nr > nc, and
// summed from nc - 1 down, which lost long gaps of tall matrices and counted
// the empty columns twice for wide ones. For square matrices the results
// are unchanged.
int init_model(int nr, int nc, int ne, struct v_struct *gold_temp_v)
{
	const size_t init_size = (size_t) (nc > nr ? nc : nr) + 1;
	uint64_t* intervals = new uint64_t[init_size]();
	uint64_t* notsmaller = new uint64_t[init_size]();
	uint64_t* notsmallerweighted = new uint64_t[init_size]();

	int64_t i = 0;
	uint64_t skipped = 0;
	for (int64_t j = 0; j < nc; j++)
	{
		int64_t lasti = -1;
		while (i < ne && (int64_t) gold_temp_v[i].col == j)
		{
			int64_t row = gold_temp_v[i].row;
			// A duplicate (row <= lasti) would give a negative gap.
			if (row > lasti && row < nr) {
				intervals[row - lasti - 1] += 1;
				lasti = row;
			} else {
				skipped++;
			}
			i++;
		}
		intervals[nr - lasti - 1] += 1;
	}
	if (skipped > 0 || i != ne) {
		fprintf(stderr, "init_model: %llu duplicate or out-of-range entries skipped, %lld of %d entries not reached\n",
		        (unsigned long long) skipped, (long long) (ne - i), ne);
	}

	// Suffix sums over the whole array; entries above nr are zero.
	notsmaller[init_size - 1] = intervals[init_size - 1];
	notsmallerweighted[init_size - 1] = (uint64_t) (init_size - 1) * intervals[init_size - 1];
	for (size_t d = init_size - 1; d-- > 0; )
	{
		notsmaller[d] = notsmaller[d + 1] + intervals[d];
		notsmallerweighted[d] = notsmallerweighted[d + 1] + (uint64_t) d * intervals[d];
	}

	*intervalsp = intervals;
	*notsmallerp = notsmaller;
	*notsmallerweightedp = notsmallerweighted;

	return 0;
}

uint64_t active_cols(int Ti, int nr, int nc, int ne)
{
	// if (intervalsp == NULL || notsmallerp == NULL || notsmallerweightedp == NULL)
	// {
	// 	init_model(nr, nc, ne);
	// }

	assert( intervalsp != NULL && notsmallerp != NULL && notsmallerweightedp != NULL);

	uint64_t* intervals = *intervalsp;
	uint64_t* notsmaller = *notsmallerp;
	uint64_t* notsmallerweighted = *notsmallerweightedp;
	if(Ti > nc)
		Ti = nc;


	uint64_t div = Ti;
	uint64_t res = notsmallerweighted[Ti] - ((Ti - 1)*notsmaller[Ti]);
	uint64_t all_tiles = (nr-Ti+1);
	all_tiles *= nc;

	bool overflow = (notsmallerweighted[Ti] < ((Ti - 1)*notsmaller[Ti])) || (all_tiles < res);

	if (overflow)
		res = 0;
	else
		res = all_tiles - res;


	//res /= Ti;
	double ratio = ((double) (res)/all_tiles);  //((nr-1)/Ti+1)*nc - res;
	res = ((nr-1)/Ti+1);
	res *= nc;
	res *= ratio;


    return res;
}

int pick_tile(int &Ti, int &Tk , int Nk , int cache, int nr, int nc, int ne)
{

	uint64_t lowest = -1;
	//for(int k = 32; k <= 128 ; k*=2)
	{
		for (int i = 2; i< 2*nc /*CACHE/k */ && cache/i > 0; i*=2)
		{
			uint64_t k = MIN(Nk,cache/i);
			k = k - (k %32);
			if (k <= 0)
				continue;
			// uint64_t test =  active_cols(i,true);
			uint64_t test =  active_cols(i, nr, nc, ne);

			// uint64_t model = ((uint64_t )ne )* ((uint64_t) Nk) / k *5 / 2; // sparse part

			// uint64_t model = ((uint64_t )ne )* ((uint64_t) Nk) / k *5 / 2; // sparse part
			uint64_t model = ((uint64_t )ne )* ((uint64_t) Nk) / k * 3; // sparse part
			model += test * ((uint64_t) Nk) ; // input part
			model += 2* ((uint64_t) nr)*((uint64_t) Nk); // output part
//			cout<<i<<"\t"<<test<<'\t'<<model/8<<endl;
			if (lowest == -1 || model < lowest)
			{
				lowest = model;
				Ti = i;
				Tk = k;
			}

		}
	}

	return 0;
}

int pick_tile_sddmm(int &Ti, int &Tk , int Nk , int cache, int nr, int nc, int ne)
{
	uint64_t lowest = -1;
	//for(int k = 32; k <= 128 ; k*=2)
	{
		for (int i = 2; i< 2*nc /*CACHE/k */ && cache/i > 0; i*=2)
		{
			uint64_t k = MIN(Nk,cache/i);
			k = k - (k %32);
			if (k <= 0)
				continue;
			uint64_t test =  active_cols(i, nr, nc, ne);

			uint64_t model = ((uint64_t )ne )* ((uint64_t) Nk) / k *7 / 2; // sparse part
			model += test * ((uint64_t) Nk) ; // input part
			model += 2* ((uint64_t) nr)*((uint64_t) Nk); // output part

			if (lowest == -1 || model < lowest)
			{
				lowest = model;
				Ti = i;
				Tk = k;
			}
		}
	}

	return 0;
}


#endif

