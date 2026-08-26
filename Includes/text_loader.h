#pragma once
#include "dataloader.h"



class TextProcessor {
public:
    str toLower(const str& string);              
    str removePunctuation(const str& string);       
    bool isAlpha(const str& word);                   
    Text tokenize(const str& line);                 
    Text readAllStories(const str& folderPath);     
    Text cleanText(const Text& lines);           

};

Text LoadStory(const str& path);
void Reading(Text string);
Text read_words(Text words, const int start, const int end);
