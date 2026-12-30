#include <text_loader.h>
#include <transformer.h>
#include <rl.h>

/*
Wordle and Word500 Transformer based AI model for solving wordle and word500 games.
It's trained on the valid guesses csv of 10000+ 5 letter words to predict the next best guess based on the previous guesses and their feedback.
I plan to use the trajectory based transformer reinforcement learning approach to train the model to play the game optimally.


What model to use for training?
I plan to use a transformer model with a self-attention mechanism to capture the relationships between the previous guesses and their feedback. The model will take in the previous guesses and their corresponding feedback as input and output the next best guess.
It should also be able to attend over individual letters in the guesses to capture the relationships between them. The model will be trained using a reinforcement learning approach, where the agent will receive a reward based on the number of correct letters in the guess and the number of attempts taken to guess the word correctly.

Information stream:
Characters -> Vector Embeddings
Hints -> (0,1,2), 0 for grey, 1 for yellow, 2 for green -> vector embeddings added to the character embeddings
Words -> Matrix Embeddings of the character embeddings and hint embeddings -> input to the transformer model

Model should be able to take in recurrent information about the previous guesses and their feedback to make better predictions

Initial issues that come to mind:
1. How to represent the hints in a way that the model can understand and use effectively?
2. How to handle the variable length of the input sequence (i.e., the number of previous guesses and their feedback)?
3. How to constrain matrix outputs to be valid words from the dictionary of valid guesses?
4. Attention over each word is irrelevant, how to handle individual character based attentions then map to word predictions?
*/

Text ReadCSV(const str& filepath, const int num_rows = 0)
{
    std::ifstream file(filepath); 
    if(!file) { std::cerr << "Could not initialize file opening stream.. Wrong filepath\n"; std::exit(1); }
    if (!file.is_open()) { std::cerr << "Could not open file\n"; std::exit(1); }
    std::string line;
    Text words;
    std::getline(file, line); 
    while ((num_rows == 0 || (int)words.size() < num_rows) && std::getline(file, line))
    {
        const size_t start = line.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        const size_t end = line.find_last_not_of(" \t\r\n");
        words.push_back(line.substr(start, end - start + 1));
    }
    file.close();
    return words;
}

int main()
{
    Text valid_guesses = ReadCSV("../mnist/wordle.csv", 10000);
    Reading(valid_guesses);
    return 0;
}
